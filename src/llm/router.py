"""
ASKG LLM Router
───────────────
Unified interface to ALL configured LLM providers.
- Rotates API keys round-robin within each provider
- Auto-switches to next provider on failure / rate-limit
- Respects per-provider rate limits
- Supports JSON mode when available
- Falls back to pending queue when ALL providers fail
"""

import os
import time
import json
import itertools
import requests
from typing import Optional, Iterator
from pathlib import Path

from src.utils.helpers import (
    get_logger, load_config, get_env_list, safe_json_loads,
    enqueue_pending, utc_now, retry
)

log = get_logger("askg.llm.router")


class LLMResponse:
    def __init__(self, text: str, provider: str, model: str, raw: dict = None):
        self.text = text
        self.provider = provider
        self.model = model
        self.raw = raw or {}
        self.json_data: Optional[dict] = None

    def as_json(self) -> Optional[dict]:
        if self.json_data is not None:
            return self.json_data
        self.json_data = safe_json_loads(self.text)
        return self.json_data


class ProviderKeyPool:
    """Round-robin key rotation for a provider."""

    def __init__(self, key_envs: list[str]):
        self.keys = get_env_list(key_envs)
        self._cycle: Iterator[str] = itertools.cycle(self.keys) if self.keys else iter([])
        self._exhausted_keys: set[str] = set()
        self._cooldown_until: dict[str, float] = {}

    def next_key(self) -> Optional[str]:
        if not self.keys:
            return None
        now = time.monotonic()
        # Try each key once to find a non-cooled one
        for _ in range(len(self.keys)):
            key = next(self._cycle)
            if key not in self._exhausted_keys:
                cooldown = self._cooldown_until.get(key, 0)
                if now >= cooldown:
                    return key
        return None

    def mark_rate_limited(self, key: str, cooldown_seconds: int = 60) -> None:
        self._cooldown_until[key] = time.monotonic() + cooldown_seconds
        log.warning("Key ...%s rate-limited, cooling down %ds", key[-8:], cooldown_seconds)

    def mark_invalid(self, key: str) -> None:
        self._exhausted_keys.add(key)
        log.error("Key ...%s marked invalid/exhausted", key[-8:])

    def has_keys(self) -> bool:
        return bool(self.keys) and len(self._exhausted_keys) < len(self.keys)


class ProviderClient:
    """Wraps a single LLM provider configuration."""

    def __init__(self, cfg: dict):
        self.name: str = cfg["name"]
        self.enabled: bool = cfg.get("enabled", False)
        self.api_base: str = cfg.get("api_base", "")
        self.models: dict = cfg.get("models", {})
        self.rate_limit: dict = cfg.get("rate_limit", {})
        self.supports_json_mode: bool = cfg.get("supports_json_mode", False)
        self.extra_headers: dict = cfg.get("extra_headers", {})
        self.module_path: Optional[str] = cfg.get("module_path")

        # Dynamic API base (e.g., Ollama with Cloudflare URL)
        self.api_base_env: Optional[str] = cfg.get("api_base_env")
        if self.api_base_env:
            dynamic_url = os.environ.get(self.api_base_env, "")
            if dynamic_url:
                self.api_base = dynamic_url.rstrip("/")

        self.key_pool = ProviderKeyPool(cfg.get("key_envs", []))
        self._rpm = self.rate_limit.get("requests_per_minute", 30)
        self._last_call = 0.0
        self._call_interval = 60.0 / max(self._rpm, 1)

    def _throttle(self) -> None:
        now = time.monotonic()
        wait = self._call_interval - (now - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def get_model(self, task_tier: str) -> str:
        return self.models.get(task_tier, self.models.get("quality", ""))

    def _maybe_trigger_kaggle_ollama(self) -> None:
        """
        For the ollama_kaggle provider specifically: if no live tunnel URL
        is set yet, trigger the Kaggle notebook now (lazy — only pays the
        ~2-5min startup cost when this provider is actually reached, i.e.
        all faster providers above it already failed).
        """
        if self.name != "ollama_kaggle":
            return
        current = os.environ.get(self.api_base_env or "", "")
        if current:
            self.api_base = current.rstrip("/")
            return
        try:
            from src.llm.kaggle_ollama_trigger import get_kaggle_trigger
            trigger = get_kaggle_trigger()
            url = trigger.ensure_ollama_running()
            if url:
                self.api_base = url.rstrip("/")
                log.info("Kaggle Ollama tunnel acquired: %s", self.api_base)
            else:
                log.warning("Kaggle Ollama trigger failed — no tunnel available")
        except Exception as e:
            log.warning("Kaggle Ollama trigger error: %s", e)

    def call(self, messages: list[dict], model: str, max_tokens: int = 2048,
             temperature: float = 0.1, json_mode: bool = False) -> Optional[LLMResponse]:
        """Make one API call. Returns None on failure."""
        if not self.enabled:
            return None

        self._maybe_trigger_kaggle_ollama()
        if self.name == "ollama_kaggle" and not self.api_base:
            return None  # Trigger failed, nothing to call

        self._throttle()

        # --- Special: Huggingface (different API format) ---
        if self.name == "huggingface":
            return self._call_hf(messages, model, max_tokens, temperature)

        # --- Special: Cohere (different API format) ---
        if self.name == "cohere":
            return self._call_cohere(messages, model, max_tokens, temperature)

        # --- Special: Gemini (different API format) ---
        if self.name == "gemini":
            return self._call_gemini(messages, model, max_tokens, temperature, json_mode)

        # --- OpenAI-compatible (Groq, OpenRouter, Together, OpenAI, Mistral, Ollama) ---
        return self._call_openai_compat(messages, model, max_tokens, temperature, json_mode)

    def _call_openai_compat(self, messages, model, max_tokens, temperature, json_mode) -> Optional[LLMResponse]:
        key = self.key_pool.next_key()
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers
        }
        if key:
            headers["Authorization"] = f"Bearer {key}"

        body: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if json_mode and self.supports_json_mode:
            body["response_format"] = {"type": "json_object"}

        try:
            resp = requests.post(
                f"{self.api_base}/chat/completions",
                headers=headers,
                json=body,
                timeout=60
            )
            if resp.status_code == 429:
                if key:
                    self.key_pool.mark_rate_limited(key, cooldown_seconds=90)
                if self.name == "ollama_kaggle":
                    self._rotate_kaggle_on_failure()
                return None
            if resp.status_code in (401, 403):
                if key:
                    self.key_pool.mark_invalid(key)
                return None
            if resp.status_code != 200:
                log.warning("[%s] HTTP %d: %s", self.name, resp.status_code, resp.text[:300])
                return None

            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return LLMResponse(text=content, provider=self.name, model=model, raw=data)

        except requests.Timeout:
            log.warning("[%s] Request timeout", self.name)
            if self.name == "ollama_kaggle":
                self._rotate_kaggle_on_failure()
            return None
        except Exception as e:
            log.warning("[%s] Error: %s", self.name, e)
            if self.name == "ollama_kaggle":
                self._rotate_kaggle_on_failure()
            return None

    def _rotate_kaggle_on_failure(self) -> None:
        """Tunnel died or rate-limited — rotate to next Kaggle account."""
        try:
            from src.llm.kaggle_ollama_trigger import get_kaggle_trigger
            trigger = get_kaggle_trigger()
            new_url = trigger.rotate_on_failure()
            if new_url:
                self.api_base = new_url.rstrip("/")
                log.info("Ollama rotated to new Kaggle tunnel: %s", self.api_base)
            else:
                self.api_base = ""
        except Exception as e:
            log.warning("Kaggle rotation error: %s", e)

    def _call_gemini(self, messages, model, max_tokens, temperature, json_mode) -> Optional[LLMResponse]:
        key = self.key_pool.next_key()
        if not key:
            return None

        # Convert OpenAI messages → Gemini format
        gemini_contents = []
        system_prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                system_prompt = msg["content"]
            elif msg["role"] == "user":
                gemini_contents.append({
                    "role": "user",
                    "parts": [{"text": msg["content"]}]
                })
            elif msg["role"] == "assistant":
                gemini_contents.append({
                    "role": "model",
                    "parts": [{"text": msg["content"]}]
                })

        body: dict = {
            "contents": gemini_contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            }
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"

        url = f"{self.api_base}/models/{model}:generateContent?key={key}"
        try:
            resp = requests.post(url, json=body, timeout=60)
            if resp.status_code == 429:
                self.key_pool.mark_rate_limited(key, 90)
                return None
            if resp.status_code != 200:
                log.warning("[gemini] HTTP %d: %s", resp.status_code, resp.text[:300])
                return None
            data = resp.json()
            content = data["candidates"][0]["content"]["parts"][0]["text"]
            return LLMResponse(text=content, provider="gemini", model=model, raw=data)
        except Exception as e:
            log.warning("[gemini] Error: %s", e)
            return None

    def _call_hf(self, messages, model, max_tokens, temperature) -> Optional[LLMResponse]:
        key = self.key_pool.next_key()
        if not key:
            return None
        # Build simple prompt from messages
        prompt = "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in messages)
        prompt += "\n[ASSISTANT]:"

        url = f"{self.api_base}/{model}"
        headers = {"Authorization": f"Bearer {key}"}
        body = {
            "inputs": prompt,
            "parameters": {"max_new_tokens": max_tokens, "temperature": temperature}
        }
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=90)
            if resp.status_code == 503:
                log.info("[huggingface] Model loading, will retry...")
                time.sleep(20)
                return None
            if resp.status_code == 429:
                self.key_pool.mark_rate_limited(key, 120)
                return None
            if resp.status_code != 200:
                return None
            data = resp.json()
            # HF returns list of generated_text
            if isinstance(data, list) and data:
                text = data[0].get("generated_text", "")
                # Strip the prompt prefix
                if "[ASSISTANT]:" in text:
                    text = text.split("[ASSISTANT]:")[-1].strip()
                return LLMResponse(text=text, provider="huggingface", model=model)
            return None
        except Exception as e:
            log.warning("[huggingface] Error: %s", e)
            return None

    def _call_cohere(self, messages, model, max_tokens, temperature) -> Optional[LLMResponse]:
        key = self.key_pool.next_key()
        if not key:
            return None
        # Extract user message and system
        user_msg = ""
        system_msg = ""
        chat_history = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            elif m["role"] == "user":
                user_msg = m["content"]

        body = {
            "model": model,
            "message": user_msg,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_msg:
            body["preamble"] = system_msg

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }
        try:
            resp = requests.post(f"{self.api_base}/chat", headers=headers, json=body, timeout=60)
            if resp.status_code == 429:
                self.key_pool.mark_rate_limited(key, 120)
                return None
            if resp.status_code != 200:
                return None
            data = resp.json()
            text = data.get("text", "")
            return LLMResponse(text=text, provider="cohere", model=model)
        except Exception as e:
            log.warning("[cohere] Error: %s", e)
            return None


class LLMRouter:
    """
    Master router: tries providers in priority order.
    Automatically switches on failure/rate-limit.
    """

    def __init__(self):
        cfg = load_config("llm_providers.yaml")
        self.llm_cfg = cfg["llm"]
        self.task_map = cfg.get("task_model_assignment", {})
        self.providers: list[ProviderClient] = []
        for p_cfg in cfg.get("providers", []):
            client = ProviderClient(p_cfg)
            if client.enabled:
                self.providers.append(client)
                log.info("LLM Provider loaded: %s (keys: %d)", client.name,
                         len(client.key_pool.keys))

        if not self.providers:
            log.error("NO LLM PROVIDERS ENABLED. Check llm_providers.yaml and env vars.")

    def _get_tier(self, task: str) -> str:
        return self.task_map.get(task, "quality")

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        task: str = "default",
        json_mode: bool = False,
        max_tokens: int = 2048,
        temperature: Optional[float] = None,
    ) -> Optional[LLMResponse]:
        """
        Try all providers in order. Return first successful response.
        Falls back to pending queue if ALL fail.
        """
        tier = self._get_tier(task)
        if temperature is None:
            temperature = (
                self.llm_cfg.get("extraction_temperature", 0.1)
                if task in ("extract_entities", "extract_triples", "cross_verify")
                else self.llm_cfg.get("summarization_temperature", 0.3)
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        for provider in self.providers:
            if not provider.key_pool.has_keys() and provider.key_pool.keys:
                log.debug("Skipping %s — all keys cooled/invalid", provider.name)
                continue

            model = provider.get_model(tier)
            if not model:
                continue

            log.info("Trying provider=%s model=%s task=%s", provider.name, model, task)
            response = provider.call(
                messages=messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
            )
            if response is not None:
                log.info("✓ provider=%s succeeded", provider.name)
                return response
            else:
                # Try fallback model within same provider
                fallback_model = provider.models.get("fallback")
                if fallback_model and fallback_model != model:
                    log.info("Trying fallback model %s on %s", fallback_model, provider.name)
                    response = provider.call(
                        messages=messages,
                        model=fallback_model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        json_mode=json_mode,
                    )
                    if response is not None:
                        return response

        log.error("ALL LLM providers failed for task=%s. Adding to pending queue.", task)
        enqueue_pending({
            "task": task,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt[:500],  # truncate for storage
            "failed_at": utc_now()
        })
        return None

    def complete_with_json(
        self,
        system_prompt: str,
        user_prompt: str,
        task: str = "default",
    ) -> Optional[dict]:
        """Convenience: complete and parse JSON response."""
        response = self.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            task=task,
            json_mode=True,
        )
        if response is None:
            return None
        result = response.as_json()
        if result is None:
            log.warning("LLM returned non-JSON for task=%s. Raw: %s", task, response.text[:200])
        return result

    def complete_chunked(
        self,
        system_prompt: str,
        text: str,
        task: str = "extract_entities",
        max_chars: int = 10000,
    ) -> list[dict]:
        """Process long text in chunks, aggregating JSON results."""
        from src.utils.helpers import chunk_text
        chunks = chunk_text(text, max_chars=max_chars)
        results = []
        log.info("Processing %d chunks for task=%s", len(chunks), task)
        for i, chunk in enumerate(chunks):
            log.info("Chunk %d/%d", i + 1, len(chunks))
            result = self.complete_with_json(
                system_prompt=system_prompt,
                user_prompt=f"[CHUNK {i+1}/{len(chunks)}]\n\n{chunk}",
                task=task,
            )
            if result:
                results.append(result)
        return results


# ── G4F Adapter injection ─────────────────────────────────────────────────────

class _G4FProviderBridge(ProviderClient):
    """
    Wraps G4FProviderClient so it fits the ProviderClient interface
    used by LLMRouter's provider list. Loaded lazily — g4f is optional.
    """

    def __init__(self, cfg: dict):
        # Don't call super().__init__() — we override everything
        self.name = "g4f_router"
        self.enabled = cfg.get("enabled", False)
        self.models = cfg.get("models", {
            "fast": "gpt-4o-mini",
            "quality": "gpt-4o",
            "fallback": "gpt-3.5-turbo",
        })
        self.supports_json_mode = True
        self.extra_headers = {}
        self._rpm = cfg.get("rate_limit", {}).get("requests_per_minute", 30)
        self._last_call = 0.0
        self._call_interval = 60.0 / max(self._rpm, 1)
        self._cfg = cfg

        # Lazy G4F client
        self._g4f: Optional[object] = None

    def _get_g4f(self):
        if self._g4f is None:
            try:
                from src.llm.g4f_adapter import G4FProviderClient
                self._g4f = G4FProviderClient(self._cfg)
            except Exception as e:
                log.warning("G4F adapter load failed: %s", e)
        return self._g4f

    @property
    def key_pool(self):
        class _Stub:
            keys = []
            def has_keys(self): return True
            def next_key(self): return None
            def mark_rate_limited(self, *a, **k): pass
            def mark_invalid(self, *a, **k): pass
        return _Stub()

    def get_model(self, task_tier: str) -> str:
        return self.models.get(task_tier, "g4f-auto")

    def call(self, messages, model, max_tokens=2048,
             temperature=0.1, json_mode=False):
        g4f = self._get_g4f()
        if g4f is None:
            return None
        return g4f.call(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=json_mode,
        )


# ── Singleton ─────────────────────────────────────────────────────────────────
_router_instance: Optional[LLMRouter] = None

def get_router() -> LLMRouter:
    global _router_instance
    if _router_instance is None:
        _router_instance = LLMRouter()
        # Inject G4F as a provider if configured
        cfg = load_config("llm_providers.yaml")
        for p_cfg in cfg.get("providers", []):
            if p_cfg["name"] == "g4f_router" and p_cfg.get("enabled", False):
                bridge = _G4FProviderBridge(p_cfg)
                _router_instance.providers.append(bridge)
                log.info("G4F Router injected as provider (with proxy rotation)")
                break
    return _router_instance
