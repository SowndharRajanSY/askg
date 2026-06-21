"""
ASKG RAG Query API
───────────────────
FastAPI server exposing the knowledge base for downstream use:
- POST /search — semantic vector search
- POST /graph/query — Cypher query passthrough (read-only)
- GET  /health — storage health check
- GET  /stats  — knowledge base statistics

Protected by Bearer token authentication.
Deploy free on Render.com / Fly.io / Railway free tier.
"""

import os
import json
from typing import Optional
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add project root to path (when running from repo root)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.vector.writer import get_vector_writer
from src.graph.writer import get_graph_writer
from src.utils.helpers import get_logger, get_env

log = get_logger("askg.api")

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ASKG Knowledge API",
    description="Autonomous Security Knowledge Graph — RAG & Graph Query Interface",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Lock this down in production
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

# ── Auth ──────────────────────────────────────────────────────────────────────
security = HTTPBearer()
VALID_TOKENS = set(filter(None, [
    get_env("ASKG_API_TOKEN_1"),
    get_env("ASKG_API_TOKEN_2"),
    get_env("ASKG_API_TOKEN_3"),
]))

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    if not VALID_TOKENS:
        raise HTTPException(status_code=500, detail="API tokens not configured")
    if credentials.credentials not in VALID_TOKENS:
        raise HTTPException(status_code=403, detail="Invalid API token")
    return credentials.credentials


# ── Request / Response models ─────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    category: Optional[str] = None        # web|api|mobile|infra|cloud
    content_type: Optional[str] = None    # article|advisory|writeup|tool-release
    min_confidence: float = 0.0

class SearchResult(BaseModel):
    score: float
    url: str
    title: str
    chunk_type: str
    chunk_text: str
    source_name: str
    category: str
    confidence: float
    tags: list

class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total: int

class GraphQueryRequest(BaseModel):
    cypher: str
    params: dict = {}
    limit: int = 50

class HealthResponse(BaseModel):
    status: str
    storage: dict

class StatsResponse(BaseModel):
    node_counts: dict
    edge_count: int
    vector_count: int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Check connectivity to all storage backends."""
    vw = get_vector_writer()
    gw = get_graph_writer()
    storage_status = {
        "qdrant":  vw._qdrant.is_available(),
        "neo4j":   gw._neo4j.is_available(),
        "supabase_vector": vw._supabase.is_available(),
        "supabase_graph":  gw._supabase.is_available(),
    }
    all_ok = any(storage_status.values())
    return HealthResponse(
        status="ok" if all_ok else "degraded",
        storage=storage_status,
    )


@app.post("/search", response_model=SearchResponse)
async def semantic_search(
    req: SearchRequest,
    token: str = Depends(verify_token),
):
    """
    Semantic vector search over the knowledge base.
    Returns top-k most relevant knowledge chunks.
    """
    if not req.query or len(req.query.strip()) < 3:
        raise HTTPException(status_code=400, detail="Query too short")

    vw = get_vector_writer()
    raw_results = vw.search(
        query=req.query.strip(),
        limit=req.limit * 2,       # Fetch extra to filter by confidence
        category=req.category,
        content_type=req.content_type,
    )

    results = []
    for r in raw_results:
        payload = r.get("payload", {})
        score = r.get("score", 0.0)
        confidence = payload.get("confidence", 0.5)

        if confidence < req.min_confidence:
            continue

        results.append(SearchResult(
            score=round(score, 4),
            url=payload.get("url", ""),
            title=payload.get("title", ""),
            chunk_type=payload.get("chunk_type", ""),
            chunk_text=payload.get("chunk_text", ""),
            source_name=payload.get("source_name", ""),
            category=payload.get("category", ""),
            confidence=confidence,
            tags=payload.get("tags", []),
        ))

        if len(results) >= req.limit:
            break

    return SearchResponse(
        query=req.query,
        results=results,
        total=len(results),
    )


@app.post("/graph/query")
async def graph_query(
    req: GraphQueryRequest,
    token: str = Depends(verify_token),
):
    """
    Execute a read-only Cypher query against Neo4j.
    Only MATCH queries allowed — no mutations.
    """
    cypher = req.cypher.strip().upper()

    # Safety: only allow read queries
    forbidden = ("CREATE", "MERGE", "DELETE", "SET", "REMOVE", "DROP", "CALL")
    if any(kw in cypher for kw in forbidden):
        raise HTTPException(
            status_code=400,
            detail="Only MATCH (read-only) queries are allowed"
        )

    gw = get_graph_writer()
    if not gw._neo4j.is_available():
        raise HTTPException(status_code=503, detail="Neo4j not available")

    try:
        limit = min(req.limit, 200)   # Hard cap
        full_cypher = req.cypher.strip()
        if "LIMIT" not in full_cypher.upper():
            full_cypher += f" LIMIT {limit}"

        with gw._neo4j._driver.session(database=gw._neo4j.database) as session:
            result = session.run(full_cypher, req.params)
            rows = [dict(record) for record in result]
            return {"results": rows, "count": len(rows)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Query error: {str(e)}")


@app.get("/graph/stats", response_model=StatsResponse)
async def graph_stats(token: str = Depends(verify_token)):
    """Return node/edge counts from the knowledge graph."""
    gw = get_graph_writer()
    if not gw._neo4j.is_available():
        raise HTTPException(status_code=503, detail="Neo4j not available")

    try:
        node_labels = [
            "Technique", "Tool", "Vulnerability", "Command",
            "Concept", "Product", "ThreatActor", "Source"
        ]
        node_counts = {}
        with gw._neo4j._driver.session(database=gw._neo4j.database) as session:
            for label in node_labels:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS cnt")
                node_counts[label] = result.single()["cnt"]

            edge_result = session.run("MATCH ()-[r]->() RETURN count(r) AS cnt")
            edge_count = edge_result.single()["cnt"]

        return StatsResponse(
            node_counts=node_counts,
            edge_count=edge_count,
            vector_count=-1,   # Qdrant count requires separate API call
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    return {
        "service": "ASKG Knowledge API",
        "version": "1.0.0",
        "endpoints": ["/health", "/search", "/graph/query", "/graph/stats", "/docs"],
    }


# ── Run locally ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
