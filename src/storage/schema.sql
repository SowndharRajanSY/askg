-- ============================================================
-- ASKG — Supabase Postgres Schema
-- Run this in Supabase SQL Editor to initialise all tables.
-- ============================================================

-- Enable pgvector extension for embeddings fallback
CREATE EXTENSION IF NOT EXISTS vector;

-- ── Sources (article metadata) ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS articles (
    url              TEXT PRIMARY KEY,
    title            TEXT,
    source_name      TEXT,
    category         TEXT,
    content_type     TEXT,
    published_date   TEXT,
    tags             JSONB DEFAULT '[]',
    word_count       INT DEFAULT 0,
    confidence       FLOAT DEFAULT 0.5,
    verified         BOOLEAN DEFAULT FALSE,
    tldr             TEXT,
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_articles_source    ON articles(source_name);
CREATE INDEX IF NOT EXISTS idx_articles_category  ON articles(category);
CREATE INDEX IF NOT EXISTS idx_articles_updated   ON articles(updated_at DESC);

-- ── Knowledge Graph nodes (fallback when Neo4j unavailable) ──────────────────
CREATE TABLE IF NOT EXISTS kg_sources (
    url              TEXT PRIMARY KEY,
    title            TEXT,
    source_name      TEXT,
    category         TEXT,
    published_date   TEXT,
    confidence       FLOAT DEFAULT 0.5,
    verified         BOOLEAN DEFAULT FALSE,
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS kg_nodes (
    id               BIGSERIAL PRIMARY KEY,
    name             TEXT NOT NULL,
    node_type        TEXT NOT NULL,
    data             JSONB DEFAULT '{}',
    source_url       TEXT REFERENCES kg_sources(url) ON DELETE SET NULL,
    confidence       FLOAT DEFAULT 0.5,
    source_count     INT DEFAULT 1,
    first_seen       TIMESTAMPTZ DEFAULT NOW(),
    updated_at       TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (name, node_type)
);
CREATE INDEX IF NOT EXISTS idx_kg_nodes_type ON kg_nodes(node_type);
CREATE INDEX IF NOT EXISTS idx_kg_nodes_name ON kg_nodes(name);

CREATE TABLE IF NOT EXISTS kg_edges (
    id               BIGSERIAL PRIMARY KEY,
    subject          TEXT NOT NULL,
    subject_type     TEXT NOT NULL,
    relationship     TEXT NOT NULL,
    object           TEXT NOT NULL,
    object_type      TEXT NOT NULL,
    context          TEXT,
    confidence       FLOAT DEFAULT 0.5,
    source_url       TEXT,
    count            INT DEFAULT 1,
    first_seen       TIMESTAMPTZ DEFAULT NOW(),
    updated_at       TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (subject, relationship, object)
);
CREATE INDEX IF NOT EXISTS idx_kg_edges_subject ON kg_edges(subject);
CREATE INDEX IF NOT EXISTS idx_kg_edges_object  ON kg_edges(object);
CREATE INDEX IF NOT EXISTS idx_kg_edges_rel     ON kg_edges(relationship);

-- ── Vector embeddings (pgvector fallback) ────────────────────────────────────
CREATE TABLE IF NOT EXISTS knowledge_embeddings (
    point_id         TEXT PRIMARY KEY,
    url              TEXT,
    chunk_type       TEXT,
    chunk_text       TEXT,
    embedding        vector(384),    -- all-MiniLM-L6-v2 output
    confidence       FLOAT DEFAULT 0.5,
    metadata         JSONB DEFAULT '{}',
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);
-- IVFFlat index for approximate nearest-neighbour search
CREATE INDEX IF NOT EXISTS idx_embeddings_vec
    ON knowledge_embeddings USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- ── Pipeline run logs ────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id           TEXT PRIMARY KEY,
    stage            TEXT,
    mode             TEXT,
    status           TEXT,
    collected        INT DEFAULT 0,
    extracted        INT DEFAULT 0,
    verified         INT DEFAULT 0,
    graph_ok         INT DEFAULT 0,
    vector_ok        INT DEFAULT 0,
    skipped          INT DEFAULT 0,
    errors           INT DEFAULT 0,
    duration_s       INT DEFAULT 0,
    notes            TEXT,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

-- ── Source health tracking ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS source_health (
    source_name      TEXT PRIMARY KEY,
    successes        INT DEFAULT 0,
    failures         INT DEFAULT 0,
    last_success     TIMESTAMPTZ,
    last_failure     TIMESTAMPTZ,
    last_error       TEXT,
    updated_at       TIMESTAMPTZ DEFAULT NOW()
);

-- ── Semantic search function (pgvector) ──────────────────────────────────────
CREATE OR REPLACE FUNCTION search_knowledge(
    query_embedding  vector(384),
    match_count      INT DEFAULT 10,
    filter_category  TEXT DEFAULT NULL
)
RETURNS TABLE (
    point_id   TEXT,
    url        TEXT,
    chunk_type TEXT,
    chunk_text TEXT,
    confidence FLOAT,
    metadata   JSONB,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        ke.point_id,
        ke.url,
        ke.chunk_type,
        ke.chunk_text,
        ke.confidence,
        ke.metadata,
        1 - (ke.embedding <=> query_embedding) AS similarity
    FROM knowledge_embeddings ke
    WHERE
        filter_category IS NULL
        OR ke.metadata->>'category' = filter_category
    ORDER BY ke.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
