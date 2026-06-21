# ASKG — Autonomous Security Knowledge Graph

> A self-updating, LLM-powered security knowledge base that continuously collects, extracts, cross-verifies, and stores cybersecurity intelligence from across the internet — automatically, for free.

---

## What It Does

```
Internet Sources                    Pipeline                        Storage
─────────────────    ─────────────────────────────────────    ──────────────────
RSS Blogs            Collect → Clean → LLM Extract             Neo4j (Graph DB)
HackerOne reports        │         │         │                 Qdrant (Vectors)
NVD/CVE feeds            │         ▼         ▼                 Supabase (Meta)
GitHub advisories    Dedup     Entities   Triples   ──────►    Cloudflare R2 (Blobs)
Reddit r/netsec      check     Tools      Relations
YouTube talks                  CVEs       Concepts
ArXiv papers              LLM Cross-Verify (2-3 sources)
                          Confidence scoring → 0.0–1.0
                          Only trusted data stored
```

Every 24 hours on GitHub Actions (free, unlimited on public repos).

---

## Architecture

```
askg/
├── src/
│   ├── collectors/          # Stage 1: Data collection
│   │   ├── rss_collector.py       — 25+ security RSS feeds
│   │   ├── github_collector.py    — trending repos, advisories, releases
│   │   └── multi_collector.py     — HackerOne, Reddit, NVD, ArXiv, YouTube
│   │
│   ├── extractors/          # Stage 2: Content cleaning
│   │   └── content.py             — multi-strategy HTML→text (trafilatura/readability/BS4)
│   │
│   ├── llm/                 # Stage 3: LLM knowledge extraction
│   │   ├── router.py              — unified provider router (all APIs + G4F)
│   │   ├── extractor.py           — entities, triples, summaries
│   │   ├── g4f_adapter.py         — G4F free LLM integration
│   │   ├── g4f_router.py          — G4F model priority + fallback router
│   │   └── proxy_rotator.py       — IP rotation on 429 rate-limits
│   │
│   ├── verification/        # Stage 4: Cross-verification
│   │   └── engine.py              — multi-source consensus, LLM-as-judge
│   │
│   ├── graph/               # Stage 5: Knowledge graph
│   │   └── writer.py              — Neo4j MERGE writer + Supabase fallback
│   │
│   ├── vector/              # Stage 6: RAG embeddings
│   │   └── writer.py              — sentence-transformers + Qdrant/pgvector
│   │
│   ├── storage/             # Blob + metadata storage
│   │   ├── manager.py             — R2 → B2 → Supabase routing
│   │   └── schema.sql             — Supabase table definitions
│   │
│   ├── utils/
│   │   ├── helpers.py             — config, logging, hashing, retry
│   │   └── fetcher.py             — anti-blocking HTTP with UA rotation
│   │
│   ├── pipeline.py          # Master orchestrator
│   └── api.py               # FastAPI RAG server
│
├── config/
│   ├── sources.yaml         # All data sources + credentials config
│   ├── llm_providers.yaml   # LLM providers + API key slots
│   ├── storage.yaml         # Storage backends + credentials config
│   └── prompts/             # LLM prompt templates
│
├── .github/workflows/
│   ├── daily_collect.yml    # Daily cron (06:00 UTC)
│   └── weekly_deep_scan.yml # Weekly cron (Sun 02:00 UTC)
│
└── data/state/              # Dedup hashes, run logs (committed to repo)
```

---

## Free Stack

| Component | Service | Free Limit |
|-----------|---------|------------|
| Compute/Cron | GitHub Actions (public repo) | **Unlimited** |
| Graph DB | Neo4j AuraDB Free | 50k nodes, 175k edges |
| Vector DB | Qdrant Cloud Free | 1GB |
| Blob Storage | Cloudflare R2 | 10GB, no egress fees |
| Blob Fallback | Backblaze B2 | 10GB |
| Metadata DB | Supabase Postgres | 500MB |
| LLM (primary) | Groq (Llama 3.3 70B) | Generous free limits |
| LLM (backup) | Gemini Flash, OpenRouter free | Multiple free tiers |
| LLM (free unlimited) | G4F Router | No API key needed |
| Embeddings | sentence-transformers (local) | Unlimited |
| Search | DuckDuckGo (no key) + Brave (2k/month) | Free |

---

## LLM Provider Chain

Providers are tried in this order on each call. On rate-limit or error, the next provider is automatically used:

```
1. Groq          (up to 5 API keys, round-robin)
2. Gemini Flash  (up to 3 API keys)
3. OpenRouter    (up to 4 keys, 20+ free models)
4. Together AI
5. Cohere
6. Mistral AI
7. HuggingFace Inference
8. G4F Router    (free, no API keys — 200+ models with proxy rotation)
9. Ollama/Kaggle (your local model via Cloudflare tunnel — last resort)
```

**G4F + Proxy Rotation**: When G4F hits a 429, the current proxy IP is marked bad, and a new validated free proxy is automatically selected from a pool of 3000+ proxies.

---

## Quick Start

### 1. Fork & Clone
```bash
git clone https://github.com/YOUR_USERNAME/askg
cd askg
```

### 2. Set GitHub Secrets
Go to `Settings → Secrets → Actions` and add:

**Required (at least one LLM):**
```
GROQ_API_KEY_1          # Get free at console.groq.com
GEMINI_API_KEY_1        # Get free at aistudio.google.com
```

**Required (storage):**
```
NEO4J_URI               # From Neo4j AuraDB Free
NEO4J_USERNAME          # Usually 'neo4j'
NEO4J_PASSWORD          # From AuraDB
QDRANT_URL              # From cloud.qdrant.io
QDRANT_API_KEY          # From cloud.qdrant.io
SUPABASE_URL            # From supabase.com
SUPABASE_SERVICE_KEY    # From Supabase project settings
```

**Optional (improve coverage):**
```
CF_ACCOUNT_ID           # Cloudflare R2 (blob storage)
CF_R2_ACCESS_KEY_ID
CF_R2_SECRET_ACCESS_KEY
BRAVE_SEARCH_API_KEY    # brave.com/search/api (2000 free/month)
NVD_API_KEY             # nvd.nist.gov/developers (rate limit boost)
```

**Optional (more LLM capacity):**
```
GROQ_API_KEY_2 ... _5
OPENROUTER_API_KEY_1 ... _4
TOGETHER_API_KEY_1 ... _2
HF_API_KEY_1 ... _2
COHERE_API_KEY_1
MISTRAL_API_KEY_1 ... _2
```

### 3. Initialise Supabase
Run `src/storage/schema.sql` in your Supabase SQL editor.

### 4. Enable G4F (no API key needed)
In `config/llm_providers.yaml`, set:
```yaml
- name: g4f_router
  enabled: true   # ← change to true
```

### 5. Trigger First Run
Go to `Actions → ASKG Daily Collection → Run workflow`

---

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt
python -m playwright install chromium

# Copy environment template
cp .env.example .env
# Edit .env with your credentials

# Run pipeline locally
python -m src.pipeline --mode daily --max-items 10

# Start RAG API server
python src/api.py
# Visit http://localhost:8000/docs
```

---

## Query the Knowledge Base

### Semantic Search (RAG)
```python
import requests

resp = requests.post("http://localhost:8000/search",
    headers={"Authorization": "Bearer YOUR_TOKEN"},
    json={
        "query": "SSRF bypass techniques for cloud metadata",
        "limit": 5,
        "category": "web",
        "min_confidence": 0.6,
    }
)
for r in resp.json()["results"]:
    print(f"[{r['score']:.3f}] {r['title']}")
    print(f"  {r['chunk_text'][:200]}")
```

### Graph Query (Cypher)
```python
resp = requests.post("http://localhost:8000/graph/query",
    headers={"Authorization": "Bearer YOUR_TOKEN"},
    json={
        "cypher": """
            MATCH (t:Technique)-[:EXPLOITS]->(v:Vulnerability)
            WHERE v.severity = 'critical'
            RETURN t.name, v.name, v.cve_id
            LIMIT 20
        """
    }
)
```

---

## Adding Custom LLM Providers

### Add more Groq keys
In `config/llm_providers.yaml`:
```yaml
- name: groq
  key_envs:
    - GROQ_API_KEY_1
    - GROQ_API_KEY_2   # add as many as you have
    - GROQ_API_KEY_3
```
Then add the secrets in GitHub → Settings → Secrets.

### Enable G4F Router (unlimited, no keys)
```yaml
- name: g4f_router
  enabled: true
  rotate_on_ratelimit: true   # auto IP rotation on 429
```

### Add Kaggle Ollama (last resort)
```yaml
- name: ollama_kaggle
  enabled: true
  api_base_env: OLLAMA_CLOUDFLARE_URL
  kaggle_accounts:
    - username_env: KAGGLE_USERNAME_1
      key_env: KAGGLE_KEY_1
```
Place your `.ipynb` notebook in `notebooks/ollama_cloudflare_server.ipynb`.

---

## Knowledge Schema

### Graph Nodes
| Label | Key Properties |
|-------|---------------|
| `Technique` | name, description, category, attack_phase, mitre_id |
| `Tool` | name, purpose, category, command_example, url |
| `Vulnerability` | name, class, severity, cve_id, affected_product |
| `Command` | command, os, purpose, tool_dependency |
| `Concept` | name, description, category |
| `Product` | name |
| `ThreatActor` | name, type, aliases |
| `Source` | url, title, source_name, confidence, verified |

### Graph Relationships
`USES_TOOL`, `EXPLOITS`, `TARGETS`, `BYPASSES`, `REQUIRES`, `LEADS_TO`, `DETECTED_BY`, `MITIGATED_BY`, `PART_OF`, `VARIANT_OF`, `AFFECTS`, `DEVELOPED_BY`, `USED_BY`, `MENTIONS`, `REPORTS`, `CONTAINS`

---

## Roadmap

- [x] RSS, GitHub, HackerOne, NVD, Reddit, ArXiv, YouTube collectors
- [x] Multi-strategy HTML extraction (trafilatura/readability/BS4/playwright)
- [x] LLM router with 9 providers + G4F + proxy rotation
- [x] Neo4j knowledge graph with full schema
- [x] Qdrant vector store for RAG
- [x] Cross-verification with confidence scoring
- [x] GitHub Actions cron automation
- [x] FastAPI RAG query server
- [ ] Kaggle Ollama notebook integration (your `.ipynb` goes here)
- [ ] Twitter/Nitter collector
- [ ] Telegram channel collector
- [ ] Video transcript pipeline (yt-dlp + whisper)
- [ ] Graph visualization dashboard
- [ ] Agentic tool builder on top of knowledge base

---

## License
MIT — Use freely for security research and education.
