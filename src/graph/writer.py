"""
ASKG Graph Writer
──────────────────
Writes extracted knowledge into Neo4j AuraDB.
- Idempotent MERGE (safe to re-run)
- Full schema: Technique, Tool, Vulnerability, Command, Concept,
  Product, ThreatActor, Source, Claim
- Relationship edges from triple extraction
- Confidence + verification metadata on every node/edge
- Falls back to Supabase Postgres when Neo4j unavailable
"""

import json
import time
from typing import Optional
from datetime import datetime, timezone

from src.utils.helpers import get_logger, load_config, get_env, utc_now

log = get_logger("askg.graph.writer")


# ── Neo4j connection ──────────────────────────────────────────────────────────

class Neo4jWriter:

    def __init__(self):
        cfg = load_config("storage.yaml")
        g_cfg = cfg["storage"]["graph"]["neo4j_aura"]

        self.uri      = get_env(g_cfg["uri_env"], required=False)
        self.username = get_env(g_cfg["username_env"], "neo4j")
        self.password = get_env(g_cfg["password_env"], required=False)
        self.database = g_cfg.get("database", "neo4j")
        self._driver  = None
        self._available = False

        if self.uri and self.password:
            self._connect()
        else:
            log.warning("Neo4j credentials not set — graph writer offline")

    def _connect(self) -> None:
        try:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password),
                max_connection_pool_size=5,
            )
            self._driver.verify_connectivity()
            self._available = True
            log.info("Neo4j connected: %s", self.uri)
            self._ensure_constraints()
        except ImportError:
            log.error("neo4j Python driver not installed: pip install neo4j")
        except Exception as e:
            log.error("Neo4j connection failed: %s", e)

    def _ensure_constraints(self) -> None:
        """Create uniqueness constraints and indexes on first run."""
        constraints = [
            "CREATE CONSTRAINT technique_name IF NOT EXISTS FOR (n:Technique) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT tool_name IF NOT EXISTS FOR (n:Tool) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT vuln_name IF NOT EXISTS FOR (n:Vulnerability) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (n:Concept) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT product_name IF NOT EXISTS FOR (n:Product) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT actor_name IF NOT EXISTS FOR (n:ThreatActor) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT source_url IF NOT EXISTS FOR (n:Source) REQUIRE n.url IS UNIQUE",
            "CREATE CONSTRAINT command_text IF NOT EXISTS FOR (n:Command) REQUIRE n.command IS UNIQUE",
        ]
        with self._driver.session(database=self.database) as session:
            for cql in constraints:
                try:
                    session.run(cql)
                except Exception as e:
                    log.debug("Constraint already exists or error: %s", e)
        log.info("Neo4j schema constraints verified")

    def is_available(self) -> bool:
        return self._available and self._driver is not None

    def write_knowledge(self, knowledge: dict) -> bool:
        """
        Write a full knowledge record to Neo4j.
        Returns True on success.
        """
        if not self.is_available():
            return False
        try:
            source_node_id = self._write_source(knowledge)
            entities = knowledge.get("entities", {})
            triples  = knowledge.get("triples", [])
            verif    = knowledge.get("verification", {})
            confidence = verif.get("overall_confidence", 0.5)
            accepted   = verif.get("accepted", False)

            with self._driver.session(database=self.database) as session:
                # Write entity nodes
                self._write_techniques(session, entities.get("techniques", []),
                                       source_node_id, confidence, accepted)
                self._write_tools(session, entities.get("tools", []),
                                  source_node_id, confidence, accepted)
                self._write_vulnerabilities(session, entities.get("vulnerabilities", []),
                                            source_node_id, confidence, accepted)
                self._write_commands(session, entities.get("commands", []),
                                     source_node_id, confidence, accepted)
                self._write_concepts(session, entities.get("concepts", []),
                                     source_node_id, confidence, accepted)
                self._write_products(session, entities.get("products_affected", []),
                                     source_node_id, confidence, accepted)
                self._write_threat_actors(session, entities.get("threat_actors", []),
                                          source_node_id, confidence, accepted)

                # Write relationship triples
                self._write_triples(session, triples, confidence)

            log.info("Graph write complete for: %s",
                     knowledge.get("source", {}).get("url", "unknown")[:60])
            return True

        except Exception as e:
            log.error("Neo4j write error: %s", e)
            return False

    def _write_source(self, knowledge: dict) -> str:
        """MERGE Source node and return its URL (used as link key)."""
        src = knowledge.get("source", {})
        url = src.get("url", "")
        summary_data = knowledge.get("summary", {})
        verif = knowledge.get("verification", {})

        cql = """
        MERGE (s:Source {url: $url})
        ON CREATE SET
            s.title          = $title,
            s.source_name    = $source_name,
            s.category       = $category,
            s.content_type   = $content_type,
            s.published_date = $published_date,
            s.tags           = $tags,
            s.word_count     = $word_count,
            s.first_seen     = $now,
            s.tldr           = $tldr,
            s.confidence     = $confidence,
            s.verified       = $verified
        ON MATCH SET
            s.last_updated   = $now,
            s.confidence     = $confidence,
            s.verified       = $verified
        """
        with self._driver.session(database=self.database) as session:
            session.run(cql, {
                "url":          url,
                "title":        src.get("title", "")[:500],
                "source_name":  src.get("source_name", ""),
                "category":     src.get("category", ""),
                "content_type": src.get("content_type", ""),
                "published_date": src.get("published_date", ""),
                "tags":         json.dumps(src.get("tags", [])),
                "word_count":   src.get("word_count", 0),
                "now":          utc_now(),
                "tldr":         summary_data.get("tldr", "")[:1000],
                "confidence":   verif.get("overall_confidence", 0.5),
                "verified":     verif.get("accepted", False),
            })
        return url

    def _write_techniques(self, session, techniques: list, source_url: str,
                          confidence: float, accepted: bool) -> None:
        cql = """
        MERGE (t:Technique {name: $name})
        ON CREATE SET
            t.description    = $description,
            t.category       = $category,
            t.attack_phase   = $attack_phase,
            t.mitre_id       = $mitre_id,
            t.confidence     = $confidence,
            t.verified       = $verified,
            t.first_seen     = $now,
            t.source_count   = 1
        ON MATCH SET
            t.last_updated   = $now,
            t.source_count   = t.source_count + 1,
            t.confidence     = CASE WHEN $confidence > t.confidence
                               THEN $confidence ELSE t.confidence END
        WITH t
        MATCH (s:Source {url: $source_url})
        MERGE (s)-[:MENTIONS]->(t)
        """
        for tech in techniques:
            if not isinstance(tech, dict) or not tech.get("name"):
                continue
            try:
                session.run(cql, {
                    "name":         tech["name"][:200],
                    "description":  tech.get("description", "")[:1000],
                    "category":     tech.get("category", "other"),
                    "attack_phase": tech.get("attack_phase", "unknown"),
                    "mitre_id":     tech.get("mitre_id") or "",
                    "confidence":   confidence,
                    "verified":     accepted,
                    "now":          utc_now(),
                    "source_url":   source_url,
                })
            except Exception as e:
                log.debug("Technique write error (%s): %s", tech.get("name"), e)

    def _write_tools(self, session, tools: list, source_url: str,
                     confidence: float, accepted: bool) -> None:
        cql = """
        MERGE (t:Tool {name: $name})
        ON CREATE SET
            t.purpose        = $purpose,
            t.category       = $category,
            t.command_example = $command_example,
            t.url            = $tool_url,
            t.confidence     = $confidence,
            t.verified       = $verified,
            t.first_seen     = $now,
            t.source_count   = 1
        ON MATCH SET
            t.last_updated   = $now,
            t.source_count   = t.source_count + 1
        WITH t
        MATCH (s:Source {url: $source_url})
        MERGE (s)-[:MENTIONS]->(t)
        """
        for tool in tools:
            if not isinstance(tool, dict) or not tool.get("name"):
                continue
            try:
                session.run(cql, {
                    "name":           tool["name"][:200],
                    "purpose":        tool.get("purpose", "")[:500],
                    "category":       tool.get("category", "other"),
                    "command_example": tool.get("command_example") or "",
                    "tool_url":       tool.get("url") or "",
                    "confidence":     confidence,
                    "verified":       accepted,
                    "now":            utc_now(),
                    "source_url":     source_url,
                })
            except Exception as e:
                log.debug("Tool write error (%s): %s", tool.get("name"), e)

    def _write_vulnerabilities(self, session, vulns: list, source_url: str,
                               confidence: float, accepted: bool) -> None:
        cql = """
        MERGE (v:Vulnerability {name: $name})
        ON CREATE SET
            v.class          = $vuln_class,
            v.severity       = $severity,
            v.cve_id         = $cve_id,
            v.affected_product = $affected_product,
            v.description    = $description,
            v.confidence     = $confidence,
            v.verified       = $verified,
            v.first_seen     = $now,
            v.source_count   = 1
        ON MATCH SET
            v.last_updated   = $now,
            v.source_count   = v.source_count + 1,
            v.verified       = CASE WHEN $verified THEN true ELSE v.verified END
        WITH v
        MATCH (s:Source {url: $source_url})
        MERGE (s)-[:REPORTS]->(v)
        """
        for vuln in vulns:
            if not isinstance(vuln, dict) or not vuln.get("name"):
                continue
            try:
                session.run(cql, {
                    "name":            vuln["name"][:200],
                    "vuln_class":      vuln.get("class", "unknown"),
                    "severity":        vuln.get("severity", "unknown"),
                    "cve_id":          vuln.get("cve_id") or "",
                    "affected_product": vuln.get("affected_product") or "",
                    "description":     vuln.get("description", "")[:1000],
                    "confidence":      confidence,
                    "verified":        accepted,
                    "now":             utc_now(),
                    "source_url":      source_url,
                })
            except Exception as e:
                log.debug("Vuln write error (%s): %s", vuln.get("name"), e)

    def _write_commands(self, session, commands: list, source_url: str,
                        confidence: float, accepted: bool) -> None:
        cql = """
        MERGE (c:Command {command: $command})
        ON CREATE SET
            c.os             = $os,
            c.purpose        = $purpose,
            c.tool_dependency = $tool_dep,
            c.confidence     = $confidence,
            c.verified       = $verified,
            c.first_seen     = $now,
            c.source_count   = 1
        ON MATCH SET
            c.last_updated   = $now,
            c.source_count   = c.source_count + 1
        WITH c
        MATCH (s:Source {url: $source_url})
        MERGE (s)-[:CONTAINS]->(c)
        """
        for cmd in commands:
            if not isinstance(cmd, dict) or not cmd.get("command"):
                continue
            command_text = cmd["command"].strip()
            if len(command_text) > 500:
                continue  # Skip very long command blocks
            try:
                session.run(cql, {
                    "command":    command_text,
                    "os":         cmd.get("os", "any"),
                    "purpose":    cmd.get("purpose", "")[:300],
                    "tool_dep":   cmd.get("tool_dependency") or "",
                    "confidence": confidence,
                    "verified":   accepted,
                    "now":        utc_now(),
                    "source_url": source_url,
                })
            except Exception as e:
                log.debug("Command write error: %s", e)

    def _write_concepts(self, session, concepts: list, source_url: str,
                        confidence: float, accepted: bool) -> None:
        cql = """
        MERGE (c:Concept {name: $name})
        ON CREATE SET
            c.description    = $description,
            c.category       = $category,
            c.confidence     = $confidence,
            c.first_seen     = $now,
            c.source_count   = 1
        ON MATCH SET
            c.last_updated   = $now,
            c.source_count   = c.source_count + 1
        WITH c
        MATCH (s:Source {url: $source_url})
        MERGE (s)-[:MENTIONS]->(c)
        """
        for concept in concepts:
            if not isinstance(concept, dict) or not concept.get("name"):
                continue
            try:
                session.run(cql, {
                    "name":        concept["name"][:200],
                    "description": concept.get("description", "")[:500],
                    "category":    concept.get("category", "other"),
                    "confidence":  confidence,
                    "now":         utc_now(),
                    "source_url":  source_url,
                })
            except Exception as e:
                log.debug("Concept write error: %s", e)

    def _write_products(self, session, products: list, source_url: str,
                        confidence: float, accepted: bool) -> None:
        cql = """
        MERGE (p:Product {name: $name})
        ON CREATE SET
            p.confidence   = $confidence,
            p.first_seen   = $now,
            p.source_count = 1
        ON MATCH SET
            p.last_updated = $now,
            p.source_count = p.source_count + 1
        WITH p
        MATCH (s:Source {url: $source_url})
        MERGE (s)-[:MENTIONS]->(p)
        """
        for prod in products:
            name = prod if isinstance(prod, str) else prod.get("name", "") if isinstance(prod, dict) else ""
            if not name:
                continue
            try:
                session.run(cql, {
                    "name":       name[:200],
                    "confidence": confidence,
                    "now":        utc_now(),
                    "source_url": source_url,
                })
            except Exception as e:
                log.debug("Product write error: %s", e)

    def _write_threat_actors(self, session, actors: list, source_url: str,
                             confidence: float, accepted: bool) -> None:
        cql = """
        MERGE (a:ThreatActor {name: $name})
        ON CREATE SET
            a.type         = $actor_type,
            a.aliases      = $aliases,
            a.confidence   = $confidence,
            a.first_seen   = $now,
            a.source_count = 1
        ON MATCH SET
            a.last_updated = $now,
            a.source_count = a.source_count + 1
        WITH a
        MATCH (s:Source {url: $source_url})
        MERGE (s)-[:MENTIONS]->(a)
        """
        for actor in actors:
            if not isinstance(actor, dict) or not actor.get("name"):
                continue
            try:
                session.run(cql, {
                    "name":       actor["name"][:200],
                    "actor_type": actor.get("type", "unknown"),
                    "aliases":    json.dumps(actor.get("aliases", [])),
                    "confidence": confidence,
                    "now":        utc_now(),
                    "source_url": source_url,
                })
            except Exception as e:
                log.debug("ThreatActor write error: %s", e)

    def _write_triples(self, session, triples: list, confidence: float) -> None:
        """Write semantic relationship triples as graph edges."""
        # Map entity type strings to Neo4j labels
        type_label = {
            "Technique": "Technique",
            "Tool": "Tool",
            "Vulnerability": "Vulnerability",
            "Product": "Product",
            "ThreatActor": "ThreatActor",
            "Concept": "Concept",
            "Command": "Command",
            "Platform": "Product",
        }
        for triple in triples:
            if not isinstance(triple, dict):
                continue
            subj = triple.get("subject", {})
            obj  = triple.get("object", {})
            rel  = triple.get("relationship", "RELATED_TO")
            ctx  = triple.get("context", "")
            triple_conf = triple.get("confidence", confidence)

            subj_name  = subj.get("name", "")
            subj_type  = type_label.get(subj.get("type", ""), "Concept")
            obj_name   = obj.get("name", "")
            obj_type   = type_label.get(obj.get("type", ""), "Concept")

            if not subj_name or not obj_name or not rel:
                continue

            # Sanitise relationship name (must be valid Cypher identifier)
            rel_clean = rel.upper().replace(" ", "_").replace("-", "_")
            rel_clean = "".join(c for c in rel_clean if c.isalnum() or c == "_")

            # Dynamic label MERGE — we must build CQL with string formatting
            # but params protect the property values
            cql = f"""
            MERGE (a:{subj_type} {{name: $subj_name}})
            ON CREATE SET a.first_seen = $now, a.confidence = $conf, a.source_count = 1
            ON MATCH  SET a.source_count = a.source_count + 1
            MERGE (b:{obj_type} {{name: $obj_name}})
            ON CREATE SET b.first_seen = $now, b.confidence = $conf, b.source_count = 1
            ON MATCH  SET b.source_count = b.source_count + 1
            MERGE (a)-[r:{rel_clean}]->(b)
            ON CREATE SET r.context    = $context,
                          r.confidence = $conf,
                          r.first_seen = $now,
                          r.count      = 1
            ON MATCH  SET r.count      = r.count + 1,
                          r.confidence = CASE WHEN $conf > r.confidence
                                         THEN $conf ELSE r.confidence END,
                          r.last_seen  = $now
            """
            try:
                session.run(cql, {
                    "subj_name": subj_name[:200],
                    "obj_name":  obj_name[:200],
                    "context":   ctx[:500],
                    "conf":      triple_conf,
                    "now":       utc_now(),
                })
            except Exception as e:
                log.debug("Triple write error (%s -[%s]-> %s): %s",
                          subj_name, rel_clean, obj_name, e)

    def close(self) -> None:
        if self._driver:
            self._driver.close()


# ── Supabase Postgres fallback ────────────────────────────────────────────────

class SupabaseGraphFallback:
    """
    Stores graph data as JSON in Supabase Postgres when Neo4j is unavailable.
    Tables: kg_nodes, kg_edges
    """

    def __init__(self):
        cfg = load_config("storage.yaml")
        sb_cfg = cfg["storage"]["graph"]["supabase_pg"]
        self.url = get_env(sb_cfg["url_env"])
        self.key = get_env(sb_cfg["service_key_env"])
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
            log.error("Supabase upsert error (%s): %s", table, e)
            return False

    def write_knowledge(self, knowledge: dict) -> bool:
        if not self._available:
            return False
        src = knowledge.get("source", {})
        entities = knowledge.get("entities", {})
        verif = knowledge.get("verification", {})
        confidence = verif.get("overall_confidence", 0.5)
        now = utc_now()

        # Write source
        self.upsert("kg_sources", [{
            "url":          src.get("url", ""),
            "title":        src.get("title", "")[:500],
            "source_name":  src.get("source_name", ""),
            "category":     src.get("category", ""),
            "published_date": src.get("published_date", ""),
            "confidence":   confidence,
            "verified":     verif.get("accepted", False),
            "updated_at":   now,
        }])

        # Write all entity nodes as generic kg_nodes
        nodes = []
        for tech in entities.get("techniques", []):
            if isinstance(tech, dict) and tech.get("name"):
                nodes.append({
                    "name": tech["name"][:200],
                    "node_type": "Technique",
                    "data": json.dumps(tech),
                    "source_url": src.get("url", ""),
                    "confidence": confidence,
                    "updated_at": now,
                })
        for tool in entities.get("tools", []):
            if isinstance(tool, dict) and tool.get("name"):
                nodes.append({
                    "name": tool["name"][:200],
                    "node_type": "Tool",
                    "data": json.dumps(tool),
                    "source_url": src.get("url", ""),
                    "confidence": confidence,
                    "updated_at": now,
                })
        if nodes:
            self.upsert("kg_nodes", nodes)

        # Write triples as edges
        edges = []
        for triple in knowledge.get("triples", []):
            if not isinstance(triple, dict):
                continue
            edges.append({
                "subject":      triple.get("subject", {}).get("name", "")[:200],
                "subject_type": triple.get("subject", {}).get("type", ""),
                "relationship": triple.get("relationship", ""),
                "object":       triple.get("object", {}).get("name", "")[:200],
                "object_type":  triple.get("object", {}).get("type", ""),
                "context":      triple.get("context", "")[:500],
                "confidence":   triple.get("confidence", confidence),
                "source_url":   src.get("url", ""),
                "updated_at":   now,
            })
        if edges:
            self.upsert("kg_edges", edges)

        return True


# ── Unified Graph Writer ──────────────────────────────────────────────────────

class GraphWriter:
    """Routes to Neo4j primary or Supabase fallback."""

    def __init__(self):
        self._neo4j    = Neo4jWriter()
        self._supabase = SupabaseGraphFallback()

    def write(self, knowledge: dict) -> bool:
        if self._neo4j.is_available():
            ok = self._neo4j.write_knowledge(knowledge)
            if ok:
                return True
            log.warning("Neo4j write failed — trying Supabase fallback")
        if self._supabase.is_available():
            return self._supabase.write_knowledge(knowledge)
        log.error("Both Neo4j and Supabase graph fallback unavailable")
        return False

    def close(self) -> None:
        self._neo4j.close()


_writer: Optional[GraphWriter] = None

def get_graph_writer() -> GraphWriter:
    global _writer
    if _writer is None:
        _writer = GraphWriter()
    return _writer

def write_to_graph(knowledge: dict) -> bool:
    return get_graph_writer().write(knowledge)
