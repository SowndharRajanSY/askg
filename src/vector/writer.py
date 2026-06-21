"""
ASKG Vector Store Writer
─────────────────────────
Generates embeddings and stores them for RAG retrieval.
- Primary: Qdrant Cloud Free (1GB)
- Fallback: Supabase pgvector
- Embeddings: sentence-transformers all-MiniLM-L6-v2 (free, local, 384-dim)
- Metadata stored alongside vectors for rich retrieval
"""

import json
import time
import hashlib
from typing import Optional

from src.utils.helpers import get_logger, load_config, get_env, utc_now

log = get_logger("askg.vector.writer")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_DIM = 384


# ── Embedding generator ───────────────────────────────────────────────────────

class EmbeddingGenerator:
    """Generates sentence embeddings locally — no API cost."""

    def __init__(self):
        self._model = None
        self._available = False

    def _load(self) -> bool:
        if self._model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer
            log.info("Loading embedding model: %s", EMBEDDING_MODEL)
            self._model = SentenceTransformer(EMBEDDING_MODEL)
            self._available = True
            log.info("Embedding model ready (dim=%d)", VECTOR_DIM)
            return True
        except ImportError:
            log.error("sentence-transformers not installed: pip install sentence-transformers")
            return False
        except Exception as e:
            log.error("Embedding model load failed: %s", e)
            return False

    def embed(self, text: str) -> Optional[list[float]]:
        if not self._load():
            return None
        try:
            vec = self._model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        except Exception as e:
            log.error("Embedding error: %s", e)
            return None

    def embed_batch(self, texts: list[str]) -> list[Optional[list[float]]]:
        if not self._load():
            return [None] * len(texts)
        try:
            vecs = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
            return [v.tolist() for v in vecs]
        except Exception as e:
            log.error("Batch embedding error: %s", e)
            return [None] * len(texts)


_embedder: Optional[EmbeddingGenerator] = None

def get_embedder() -> EmbeddingGenerator:
    global _embedder
    if _embedder is None:
        _embedder = EmbeddingGenerator()
    return _embedder


# ── Qdrant writer ─────────────────────────────────────────────────────────────

class QdrantWriter:

    def __init__(self):
        cfg = load_config("storage.yaml")
        v_cfg = cfg["storage"]["vector"]["qdrant_cloud"]
        self.url        = get_env(v_cfg["url_env"])
        self.api_key    = get_env(v_cfg["api_key_env"])
        self.collection = v_cfg.get("collection_name", "askg_knowledge")
        self._client    = None
        self._available = False

        if self.url and self.api_key:
            self._connect()
        else:
            log.warning("Qdrant credentials not set")

    def _connect(self) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
            self._client = QdrantClient(url=self.url, api_key=self.api_key)
            # Create collection if it doesn't exist
            existing = [c.name for c in self._client.get_collections().collections]
            if self.collection not in existing:
                self._client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
                )
                log.info("Qdrant collection created: %s", self.collection)
            self._available = True
            log.info("Qdrant connected: %s", self.url)
        except ImportError:
            log.error("qdrant-client not installed: pip install qdrant-client")
        except Exception as e:
            log.error("Qdrant connection failed: %s", e)

    def is_available(self) -> bool:
        return self._available and self._client is not None

    def upsert(self, points: list[dict]) -> bool:
        """
        Upsert a list of vector points.
        Each point: {id, vector, payload}
        """
        if not self.is_available() or not points:
            return False
        try:
            from qdrant_client.models import PointStruct
            qdrant_points = [
                PointStruct(
                    id=p["id"],
                    vector=p["vector"],
                    payload=p["payload"],
                )
                for p in points
            ]
            self._client.upsert(
                collection_name=self.collection,
                points=qdrant_points,
                wait=True,
            )
            return True
        except Exception as e:
            log.error("Qdrant upsert failed: %s", e)
            return False

    def search(self, query_vector: list[float], limit: int = 10,
               filters: dict = None) -> list[dict]:
        """Search similar vectors. Returns list of {score, payload} dicts."""
        if not self.is_available():
            return []
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            qdrant_filter = None
            if filters:
                conditions = []
                for key, val in filters.items():
                    conditions.append(FieldCondition(key=key, match=MatchValue(value=val)))
                qdrant_filter = Filter(must=conditions)

            results = self._client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=limit,
                query_filter=qdrant_filter,
                with_payload=True,
            )
            return [{"score": r.score, "payload": r.payload} for r in results]
        except Exception as e:
            log.error("Qdrant search failed: %s", e)
            return []


# ── Supabase pgvector fallback ────────────────────────────────────────────────

class SupabaseVectorFallback:
    """Stores embeddings in Supabase using pgvector extension."""

    def __init__(self):
        cfg = load_config("storage.yaml")
        sb_cfg = cfg["storage"]["vector"]["supabase_pgvector"]
        self.url   = get_env(sb_cfg["url_env"])
        self.key   = get_env(sb_cfg["service_key_env"])
        self.table = sb_cfg.get("table_name", "knowledge_embeddings")
        self._available = bool(self.url and self.key)

    def is_available(self) -> bool:
        return self._available

    def _headers(self) -> dict:
        return {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates",
        }

    def upsert(self, rows: list[dict]) -> bool:
        if not self._available or not rows:
            return False
        try:
            import requests
            resp = requests.post(
                f"{self.url}/rest/v1/{self.table}",
                headers=self._headers(),
                json=rows,
                timeout=30,
            )
            return resp.status_code in (200, 201)
        except Exception as e:
            log.error("Supabase vector upsert error: %s", e)
            return False


# ── Unified Vector Writer ─────────────────────────────────────────────────────

def _stable_id(text: str) -> int:
    """Generate a stable integer ID from text (for Qdrant point IDs)."""
    h = hashlib.md5(text.encode()).hexdigest()
    return int(h[:16], 16) % (2 ** 63)


class VectorWriter:
    """Generates embeddings and writes to vector store."""

    def __init__(self):
        self._embedder = get_embedder()
        self._qdrant   = QdrantWriter()
        self._supabase = SupabaseVectorFallback()

    def write_knowledge(self, knowledge: dict) -> bool:
        """Extract text chunks from knowledge record and embed+store them."""
        src = knowledge.get("source", {})
        summary_data = knowledge.get("summary", {})
        entities = knowledge.get("entities", {})
        verif = knowledge.get("verification", {})

        url          = src.get("url", "")
        title        = src.get("title", "")
        source_name  = src.get("source_name", "")
        category     = src.get("category", "")
        content_type = src.get("content_type", "")
        confidence   = verif.get("overall_confidence", 0.5)
        accepted     = verif.get("accepted", False)
        tags         = src.get("tags", [])

        # Build text chunks to embed
        chunks = self._build_chunks(knowledge)
        if not chunks:
            log.debug("No text chunks to embed for %s", url)
            return False

        log.info("Embedding %d chunks for: %s", len(chunks), title[:60])

        # Embed all chunks in one batch (efficient)
        texts = [c["text"] for c in chunks]
        vectors = self._embedder.embed_batch(texts)

        points = []
        sb_rows = []

        for chunk, vector in zip(chunks, vectors):
            if vector is None:
                continue

            point_id = _stable_id(url + chunk["chunk_type"] + str(chunk.get("index", 0)))
            payload = {
                "url":          url,
                "title":        title,
                "source_name":  source_name,
                "category":     category,
                "content_type": content_type,
                "chunk_type":   chunk["chunk_type"],
                "chunk_text":   chunk["text"][:1500],
                "confidence":   confidence,
                "accepted":     accepted,
                "tags":         tags,
                "indexed_at":   utc_now(),
            }
            points.append({"id": point_id, "vector": vector, "payload": payload})
            sb_rows.append({
                "point_id":    str(point_id),
                "url":         url,
                "chunk_type":  chunk["chunk_type"],
                "chunk_text":  chunk["text"][:2000],
                "embedding":   json.dumps(vector),
                "confidence":  confidence,
                "metadata":    json.dumps(payload),
                "updated_at":  utc_now(),
            })

        if not points:
            return False

        # Write to primary then fallback
        success = False
        if self._qdrant.is_available():
            success = self._qdrant.upsert(points)
            if not success:
                log.warning("Qdrant upsert failed — trying Supabase")
        if not success and self._supabase.is_available():
            success = self._supabase.upsert(sb_rows)

        if success:
            log.info("Vector store: %d embeddings written for %s", len(points), url[:60])
        return success

    def _build_chunks(self, knowledge: dict) -> list[dict]:
        """Build a list of {text, chunk_type, index} dicts to embed."""
        chunks = []
        src     = knowledge.get("source", {})
        summary = knowledge.get("summary", {})
        entities = knowledge.get("entities", {})

        # 1. Article summary (highest signal)
        tldr = summary.get("tldr", "")
        detailed = summary.get("detailed_summary", "")
        if tldr:
            chunks.append({"text": f"{src.get('title','')} — {tldr}", "chunk_type": "tldr", "index": 0})
        if detailed:
            # Split detailed summary into paragraphs
            for i, para in enumerate(detailed.split("\n\n")[:4]):
                if len(para.strip()) > 80:
                    chunks.append({"text": para.strip(), "chunk_type": "summary_para", "index": i})

        # 2. Key takeaways
        for i, kp in enumerate(summary.get("key_takeaways", [])[:5]):
            if kp and len(kp) > 20:
                chunks.append({"text": kp, "chunk_type": "takeaway", "index": i})

        # 3. Techniques
        for i, tech in enumerate(entities.get("techniques", [])[:10]):
            if not isinstance(tech, dict):
                continue
            text = f"Technique: {tech.get('name','')} — {tech.get('description','')}"
            if len(text) > 30:
                chunks.append({"text": text[:800], "chunk_type": "technique", "index": i})

        # 4. Tools
        for i, tool in enumerate(entities.get("tools", [])[:8]):
            if not isinstance(tool, dict):
                continue
            text = f"Tool: {tool.get('name','')} — {tool.get('purpose','')}"
            if tool.get("command_example"):
                text += f" | Example: {tool['command_example']}"
            if len(text) > 20:
                chunks.append({"text": text[:600], "chunk_type": "tool", "index": i})

        # 5. Vulnerabilities
        for i, vuln in enumerate(entities.get("vulnerabilities", [])[:8]):
            if not isinstance(vuln, dict):
                continue
            cve = vuln.get("cve_id", "")
            text = f"Vulnerability: {vuln.get('name','')} {f'({cve})' if cve else ''} — {vuln.get('description','')}"
            if len(text) > 20:
                chunks.append({"text": text[:600], "chunk_type": "vulnerability", "index": i})

        # 6. Commands
        for i, cmd in enumerate(entities.get("commands", [])[:6]):
            if not isinstance(cmd, dict):
                continue
            text = f"Command: {cmd.get('command','')} | Purpose: {cmd.get('purpose','')}"
            if len(text) > 15:
                chunks.append({"text": text[:400], "chunk_type": "command", "index": i})

        return chunks

    def search(self, query: str, limit: int = 10,
               category: str = None, content_type: str = None) -> list[dict]:
        """Semantic search over the knowledge base."""
        vector = self._embedder.embed(query)
        if vector is None:
            return []
        filters = {}
        if category:
            filters["category"] = category
        if content_type:
            filters["content_type"] = content_type
        return self._qdrant.search(vector, limit=limit,
                                   filters=filters if filters else None)


# ── Singleton ─────────────────────────────────────────────────────────────────
_vwriter: Optional[VectorWriter] = None

def get_vector_writer() -> VectorWriter:
    global _vwriter
    if _vwriter is None:
        _vwriter = VectorWriter()
    return _vwriter

def write_to_vector_store(knowledge: dict) -> bool:
    return get_vector_writer().write_knowledge(knowledge)

def search_knowledge(query: str, limit: int = 10, **filters) -> list[dict]:
    return get_vector_writer().search(query, limit=limit, **filters)
