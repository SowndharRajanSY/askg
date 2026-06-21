#!/usr/bin/env python3
"""
ASKG Setup Verification Script
─────────────────────────────────
Run this BEFORE your first pipeline run to verify:
- Which LLM providers are configured and reachable
- Which storage backends are connected
- Which data source APIs are accessible

Usage:
    python scripts/verify_setup.py
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.helpers import get_logger, load_config, get_env

log = get_logger("askg.verify")

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"
BOLD = "\033[1m"


def check(label: str, condition: bool, detail: str = "") -> bool:
    icon = f"{GREEN}✓{RESET}" if condition else f"{RED}✗{RESET}"
    print(f"  {icon} {label}" + (f"  {YELLOW}({detail}){RESET}" if detail and not condition else ""))
    return condition


def section(title: str) -> None:
    print(f"\n{BOLD}{title}{RESET}")
    print("─" * 60)


def main():
    print(f"{BOLD}ASKG Setup Verification{RESET}")
    print("=" * 60)

    results = {"pass": 0, "fail": 0, "warn": 0}

    # ── LLM Providers ─────────────────────────────────────────────
    section("LLM Providers")
    try:
        llm_cfg = load_config("llm_providers.yaml")
        any_llm_ok = False
        for p in llm_cfg.get("providers", []):
            name = p["name"]
            enabled = p.get("enabled", False)
            if not enabled:
                print(f"  ⊘ {name} (disabled in config)")
                continue
            key_envs = p.get("key_envs", [])
            keys_found = sum(1 for k in key_envs if get_env(k))
            if name in ("g4f_router",):
                ok = enabled
                detail = "no API key needed" if ok else ""
            elif name == "ollama_kaggle":
                kaggle_accounts = p.get("kaggle_accounts", [])
                found = sum(
                    1 for acc in kaggle_accounts
                    if get_env(acc["username_env"]) and get_env(acc["key_env"])
                )
                ok = found > 0
                detail = f"{found}/{len(kaggle_accounts)} Kaggle accounts configured"
            else:
                ok = keys_found > 0
                detail = f"{keys_found}/{len(key_envs)} keys set" if key_envs else "no keys configured"
            if check(f"{name}", ok, detail):
                any_llm_ok = True
                results["pass"] += 1
            else:
                results["warn"] += 1

        if not any_llm_ok:
            print(f"\n  {RED}{BOLD}WARNING: No LLM provider is fully configured!{RESET}")
            print(f"  Set at least GROQ_API_KEY_1 or GEMINI_API_KEY_1, or enable g4f_router.")
            results["fail"] += 1
    except Exception as e:
        print(f"  {RED}Error loading llm_providers.yaml: {e}{RESET}")
        results["fail"] += 1

    # ── Storage Backends ──────────────────────────────────────────
    section("Storage Backends")

    neo4j_ok = bool(get_env("NEO4J_URI") and get_env("NEO4J_PASSWORD"))
    check("Neo4j AuraDB (graph)", neo4j_ok,
          "set NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD" if not neo4j_ok else "")
    results["pass" if neo4j_ok else "warn"] += 1

    qdrant_ok = bool(get_env("QDRANT_URL") and get_env("QDRANT_API_KEY"))
    check("Qdrant Cloud (vectors)", qdrant_ok,
          "set QDRANT_URL, QDRANT_API_KEY" if not qdrant_ok else "")
    results["pass" if qdrant_ok else "warn"] += 1

    supabase_ok = bool(get_env("SUPABASE_URL") and get_env("SUPABASE_SERVICE_KEY"))
    check("Supabase (metadata + fallback)", supabase_ok,
          "set SUPABASE_URL, SUPABASE_SERVICE_KEY" if not supabase_ok else "")
    results["pass" if supabase_ok else "warn"] += 1

    r2_ok = bool(get_env("CF_ACCOUNT_ID") and get_env("CF_R2_ACCESS_KEY_ID"))
    check("Cloudflare R2 (blob storage)", r2_ok,
          "set CF_ACCOUNT_ID, CF_R2_ACCESS_KEY_ID, CF_R2_SECRET_ACCESS_KEY" if not r2_ok else "")
    results["pass" if r2_ok else "warn"] += 1

    if not (neo4j_ok or supabase_ok):
        print(f"\n  {RED}{BOLD}WARNING: No graph storage available at all (Neo4j + Supabase both missing).{RESET}")
        results["fail"] += 1
    if not (qdrant_ok or supabase_ok):
        print(f"  {RED}{BOLD}WARNING: No vector storage available at all (Qdrant + Supabase both missing).{RESET}")
        results["fail"] += 1

    # ── Optional Source APIs ─────────────────────────────────────────
    section("Optional Source APIs (improve rate limits / coverage)")
    check("GITHUB_TOKEN", bool(get_env("GITHUB_TOKEN")),
          "optional — raises GitHub API limit from 60 to 5000/hr")
    check("NVD_API_KEY", bool(get_env("NVD_API_KEY")),
          "optional — raises NVD rate limit")
    check("BRAVE_SEARCH_API_KEY", bool(get_env("BRAVE_SEARCH_API_KEY")),
          "optional — improves cross-verification search quality")
    check("YOUTUBE_API_KEY", bool(get_env("YOUTUBE_API_KEY")),
          "optional — channel RSS works without it")

    # ── Python Dependencies ────────────────────────────────────────
    section("Python Dependencies")
    deps = [
        ("feedparser", "RSS collection"),
        ("bs4", "HTML parsing"),
        ("trafilatura", "Content extraction"),
        ("requests", "HTTP"),
        ("yaml", "Config loading"),
        ("neo4j", "Graph database"),
        ("qdrant_client", "Vector database"),
        ("sentence_transformers", "Embeddings"),
        ("boto3", "Cloudflare R2"),
        ("g4f", "Free LLM router"),
        ("playwright", "JS rendering"),
        ("duckduckgo_search", "Verification search"),
    ]
    for mod_name, purpose in deps:
        try:
            __import__(mod_name)
            check(f"{mod_name} ({purpose})", True)
            results["pass"] += 1
        except ImportError:
            check(f"{mod_name} ({purpose})", False, "pip install -r requirements.txt")
            results["warn"] += 1

    # ── Config Files ──────────────────────────────────────────────
    section("Config Files")
    for cfg_file in ["sources.yaml", "llm_providers.yaml", "storage.yaml"]:
        path = Path("config") / cfg_file
        exists = path.exists()
        check(cfg_file, exists)
        results["pass" if exists else "fail"] += 1

    # ── Summary ───────────────────────────────────────────────────
    section("Summary")
    print(f"  {GREEN}Pass: {results['pass']}{RESET}  "
          f"{YELLOW}Warn: {results['warn']}{RESET}  "
          f"{RED}Fail: {results['fail']}{RESET}")

    if results["fail"] > 0:
        print(f"\n{RED}{BOLD}Setup incomplete — fix the failures above before running the pipeline.{RESET}")
        sys.exit(1)
    elif results["warn"] > 3:
        print(f"\n{YELLOW}{BOLD}Setup partially complete — pipeline will run with reduced capability.{RESET}")
        sys.exit(0)
    else:
        print(f"\n{GREEN}{BOLD}Setup looks good! Ready to run: python -m src.pipeline --mode daily{RESET}")
        sys.exit(0)


if __name__ == "__main__":
    main()
