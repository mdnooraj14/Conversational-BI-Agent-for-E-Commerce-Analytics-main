"""
utils/rag.py  ·  Drop-in RAG layer for the Instacart BI Agent
──────────────────────────────────────────────────────────────
Components
  1. Chunker       – splits schema text + Q&A history into semantic chunks
                     with enriched metadata (row counts, column types, tags, etc.)
  2. TFIDFEmbedder – lightweight in-process vectoriser (no extra API key)
  3. VectorStore   – cosine-similarity retrieval over embedded chunks
  4. RAGPipeline   – top-level object wiring everything together

Metadata enrichments added
  - Chunk.metadata["row_count"]      : parsed row count per table chunk
  - Chunk.metadata["columns"]        : list of {name, type, nullable, pk} dicts
  - Chunk.metadata["tags"]           : semantic keyword tags derived from text
  - Chunk.metadata["created_at"]     : ISO-8601 timestamp when chunk was indexed
  - Chunk.metadata["char_length"]    : character length of the chunk text
  - Chunk.metadata["token_estimate"] : rough token estimate (chars / 4)
  - Chunk.metadata["source_detail"]  : finer-grained source label
  - Q&A chunks also carry: question, sql_snippet, turn_index

Usage (in app.py / wherever you call build_system_prompt):
    from utils.rag import RAGPipeline

    # Build once when the DB loads (store in st.session_state)
    rag = RAGPipeline(schema_context)

    # At query time, replace schema_context in build_system_prompt:
    focused_context = rag.retrieve(user_query, top_k=4)
    system_prompt   = build_system_prompt(focused_context)
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _estimate_tokens(text: str) -> int:
    """Rough token count: ~4 characters per token (GPT heuristic)."""
    return max(1, len(text) // 4)


def _extract_tags(text: str) -> List[str]:
    """
    Derive a short list of semantic keyword tags from a text chunk.
    Tags are lower-case alphanumeric tokens that appear to be domain identifiers
    (table names, column names, SQL keywords, domain terms).
    """
    DOMAIN_HINTS = {
        "orders", "products", "aisles", "departments",
        "order_products", "reorder", "reordered",
        "user_id", "order_id", "product_id", "aisle_id", "department_id",
        "days_since_prior_order", "add_to_cart_order", "order_number",
        "order_dow", "order_hour_of_day", "eval_set",
        "select", "join", "where", "group", "having", "limit",
        "count", "sum", "avg", "cast", "float",
        "reorder_rate", "basket", "frequency", "recency",
    }
    tokens = re.findall(r"[a-z_][a-z0-9_]*", text.lower())
    seen: set = set()
    tags: List[str] = []
    for tok in tokens:
        if tok in DOMAIN_HINTS and tok not in seen:
            tags.append(tok)
            seen.add(tok)
        if len(tags) >= 12:
            break
    return tags


def _parse_columns(table_body: str) -> List[Dict[str, Any]]:
    """
    Parse column definitions from a schema table body like:
      '  col_name  INTEGER (nullable)\n  other_col  VARCHAR [PK]'
    Returns a list of dicts: {name, type, nullable, pk}
    """
    columns: List[Dict[str, Any]] = []
    for line in table_body.splitlines():
        line = line.strip()
        if not line or line.startswith("--"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        col: Dict[str, Any] = {
            "name": parts[0],
            "type": parts[1],
            "nullable": "(nullable)" in line,
            "pk": "[PK]" in line,
        }
        columns.append(col)
    return columns


def _parse_row_count(text: str) -> Optional[int]:
    """Extract the integer row count from lines like '  -- 3,421,083 rows'."""
    m = re.search(r"--\s*([\d,]+)\s+rows", text)
    if m:
        try:
            return int(m.group(1).replace(",", ""))
        except ValueError:
            pass
    return None


# ─────────────────────────────────────────────────────────────
# 1. Chunk dataclass  (enriched)
# ─────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str          # "schema", "qa", "fact"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Automatically populate universal metadata fields."""
        self.metadata.setdefault("created_at", _utc_now())
        self.metadata.setdefault("char_length", len(self.text))
        self.metadata.setdefault("token_estimate", _estimate_tokens(self.text))
        self.metadata.setdefault("tags", _extract_tags(self.text))

    @property
    def table_name(self) -> Optional[str]:
        return self.metadata.get("table")

    @property
    def row_count(self) -> Optional[int]:
        return self.metadata.get("row_count")

    @property
    def columns(self) -> List[Dict[str, Any]]:
        return self.metadata.get("columns", [])

    @property
    def tags(self) -> List[str]:
        return self.metadata.get("tags", [])

    def summary(self) -> str:
        """One-line human-readable summary (useful for debugging)."""
        parts = [f"[{self.source}] {self.chunk_id}"]
        if self.table_name:
            parts.append(f"table={self.table_name}")
        if self.row_count is not None:
            parts.append(f"rows={self.row_count:,}")
        if self.columns:
            parts.append(f"cols={len(self.columns)}")
        parts.append(f"~{self.metadata.get('token_estimate', '?')} tokens")
        return "  ".join(parts)


# ─────────────────────────────────────────────────────────────
# 2. Chunker  (enriched metadata on every chunk)
# ─────────────────────────────────────────────────────────────

class Chunker:
    """
    Splits the schema context into one chunk per table + a global facts chunk.
    Also accepts Q&A pairs (previous conversation turns) as extra chunks.

    Every chunk carries enriched metadata:
      source_detail, table, row_count, columns, column_names, pk_columns,
      nullable_columns, tags, created_at, char_length, token_estimate
    """

    _TABLE_HEADER = re.compile(
        r"^(TABLE\s+\w+|##\s+\w+|\*\*\w+\*\*|--- \w+)",
        re.MULTILINE | re.IGNORECASE,
    )
    _TABLE_NAME_RE = re.compile(r"(?:TABLE|##|\*\*|---)\s*([a-z0-9_]+)", re.IGNORECASE)

    def chunk_schema(self, schema_context: str) -> List[Chunk]:
        chunks: List[Chunk] = []
        splits = self._TABLE_HEADER.split(schema_context)

        if len(splits) > 1:
            pre = splits[0].strip()
            if pre:
                chunks.append(Chunk(
                    chunk_id="schema_preamble",
                    text=pre,
                    source="schema",
                    metadata={"source_detail": "schema:preamble"},
                ))

            i = 1
            while i + 1 < len(splits):
                header = splits[i].strip()
                body   = splits[i + 1].strip()
                full_text = f"{header}\n{body}"

                m = self._TABLE_NAME_RE.search(header)
                raw_table = m.group(1).lower() if m else re.sub(r"[^a-z0-9_]", "", header.lower())

                parsed_cols = _parse_columns(body)
                row_count   = _parse_row_count(body)

                chunks.append(Chunk(
                    chunk_id=f"schema_{raw_table}",
                    text=full_text,
                    source="schema",
                    metadata={
                        "source_detail": f"schema:{raw_table}",
                        "table": raw_table,
                        "row_count": row_count,
                        "columns": parsed_cols,
                        "column_names": [c["name"] for c in parsed_cols],
                        "pk_columns": [c["name"] for c in parsed_cols if c.get("pk")],
                        "nullable_columns": [c["name"] for c in parsed_cols if c.get("nullable")],
                        "tags": _extract_tags(full_text),
                    },
                ))
                i += 2
        else:
            window, step = 1500, 750
            for idx, start in enumerate(range(0, len(schema_context), step)):
                chunk_text = schema_context[start : start + window].strip()
                if chunk_text:
                    chunks.append(Chunk(
                        chunk_id=f"schema_window_{idx}",
                        text=chunk_text,
                        source="schema",
                        metadata={
                            "source_detail": f"schema:window_{idx}",
                            "window_start": start,
                            "window_end": start + window,
                        },
                    ))

        return chunks

    def chunk_facts(self, facts: List[str]) -> List[Chunk]:
        return [
            Chunk(
                chunk_id=f"fact_{i}",
                text=fact,
                source="fact",
                metadata={
                    "source_detail": f"fact:{i}",
                    "fact_index": i,
                },
            )
            for i, fact in enumerate(facts)
        ]

    def chunk_qa(
        self,
        messages: List[dict],
        turn_offset: int = 0,
    ) -> List[Chunk]:
        """
        Convert assistant Q&A turns into retrievable chunks.
        Metadata carries: question, sql, sql_snippet, turn_index, has_sql.
        """
        chunks: List[Chunk] = []
        user_msg: Optional[str] = None
        turn_index = turn_offset

        for msg in messages:
            if msg["role"] == "user":
                user_msg = msg["content"]
            elif msg["role"] == "assistant" and user_msg:
                data = msg.get("data", {})
                sql  = data.get("sql") or ""
                expl = data.get("explanation") or msg.get("content", "")
                text = (
                    f"Question: {user_msg}\n"
                    f"SQL: {sql}\n"
                    f"Explanation: {expl}"
                ).strip()

                chunks.append(Chunk(
                    chunk_id=f"qa_{len(chunks) + turn_offset}",
                    text=text,
                    source="qa",
                    metadata={
                        "source_detail": f"qa:{turn_index}",
                        "question": user_msg,
                        "sql": sql,
                        "sql_snippet": sql[:200] if sql else "",
                        "has_sql": bool(sql),
                        "explanation_snippet": expl[:120],
                        "turn_index": turn_index,
                    },
                ))
                user_msg = None
                turn_index += 1

        return chunks


# ─────────────────────────────────────────────────────────────
# 3. TF-IDF Embedder
# ─────────────────────────────────────────────────────────────

_STOP_WORDS = frozenset(
    "a an the is are was were be been being have has had do does did "
    "will would shall should may might must can could of in on at to "
    "for with by from as and or but not that this it its we our they "
    "their which who what when where how".split()
)


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    return [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]


class TFIDFEmbedder:
    """
    Vocabulary-level TF-IDF model over a corpus of chunks.
    Call fit() once on all chunks, then transform() for any text.
    """

    def __init__(self):
        self._idf: Dict[str, float] = {}
        self._vocab: List[str] = []
        self._corpus_size: int = 0

    def fit(self, texts: List[str]) -> "TFIDFEmbedder":
        n = len(texts)
        self._corpus_size = n
        df: Counter = Counter()
        for tokens in [_tokenize(t) for t in texts]:
            for term in set(tokens):
                df[term] += 1
        self._idf = {
            term: math.log((n + 1) / (count + 1)) + 1.0
            for term, count in df.items()
        }
        self._vocab = sorted(self._idf)
        return self

    def transform(self, text: str) -> Dict[str, float]:
        tokens = _tokenize(text)
        if not tokens:
            return {}
        tf = Counter(tokens)
        total = len(tokens)
        vec: Dict[str, float] = {}
        for term, count in tf.items():
            if term in self._idf:
                vec[term] = (count / total) * self._idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)


# ─────────────────────────────────────────────────────────────
# 4. Vector Store  (metadata tag-boost)
# ─────────────────────────────────────────────────────────────

def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    return sum(a[k] * b[k] for k in a if k in b)


class VectorStore:
    """
    Stores embedded chunks and retrieves the top-k most similar to a query.
    Supports metadata tag-boost to improve recall for column/table-name queries.
    """

    def __init__(self):
        self._chunks: List[Chunk] = []
        self._vectors: List[Dict[str, float]] = []

    def add(self, chunk: Chunk, vector: Dict[str, float]) -> None:
        self._chunks.append(chunk)
        self._vectors.append(vector)

    def search(
        self,
        query_vector: Dict[str, float],
        top_k: int = 4,
        source_filter: Optional[List[str]] = None,
        query_tags: Optional[List[str]] = None,
        tag_boost: float = 0.05,
    ) -> List[Tuple[Chunk, float]]:
        """
        Returns up to top_k (chunk, score) pairs ordered by descending similarity.
        Each matching metadata tag adds `tag_boost` to a chunk's score.
        """
        query_tag_set = set(query_tags or [])
        scores: List[Tuple[Chunk, float]] = []

        for chunk, vec in zip(self._chunks, self._vectors):
            if source_filter and chunk.source not in source_filter:
                continue
            score = _cosine(query_vector, vec)
            if query_tag_set and chunk.tags:
                score += len(query_tag_set & set(chunk.tags)) * tag_boost
            scores.append((chunk, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def __len__(self) -> int:
        return len(self._chunks)

    def metadata_summary(self) -> Dict[str, Any]:
        source_counts: Counter = Counter(c.source for c in self._chunks)
        total_tokens = sum(c.metadata.get("token_estimate", 0) for c in self._chunks)
        tables = [c.table_name for c in self._chunks if c.table_name]
        return {
            "total_chunks": len(self._chunks),
            "by_source": dict(source_counts),
            "total_token_estimate": total_tokens,
            "indexed_tables": sorted(set(tables)),
            "vocab_terms": 0,
        }


# ─────────────────────────────────────────────────────────────
# 5. RAG Pipeline
# ─────────────────────────────────────────────────────────────

_INSTACART_FACTS: List[str] = [
    "days_since_prior_order is NULL for a user's very first order. Always filter with WHERE days_since_prior_order IS NOT NULL for frequency or recency analysis.",
    "Use the unified view order_products_all (UNION of order_products_prior and order_products_train) instead of the individual tables. This covers all 33M+ product rows.",
    "The eval_set column values prior, train, test are for ML splits only. For analytics always query across all rows and ignore eval_set.",
    "Product hierarchy has three levels: product belongs to aisle, aisle belongs to department. Many analytics queries need 3 to 4 table joins.",
    "The reordered column is 1 if the product was a repeat purchase by the same user and 0 for first-time purchase. Reorder rate = SUM(reordered) / CAST(COUNT(*) AS FLOAT).",
    "order_number is per-user sequential numbering. User 1 order 1 and User 2 order 1 are different orders.",
    "Use CAST(x AS FLOAT) for all percentage or ratio calculations to avoid integer division returning 0.",
    "Always add LIMIT 50 unless the user explicitly asks for all rows.",
    "For scatter or correlation charts use two numeric columns as x_col and y_col. For bar charts use a category column as x_col and a numeric column as y_col.",
    "The six CSV files are: orders, products, aisles, departments, order_products_prior, order_products_train.",
]


class RAGPipeline:
    """
    Wires chunking, embedding, and retrieval into one object.

        rag = RAGPipeline(schema_context)
        focused = rag.retrieve(user_question, chat_history, top_k=4)
        system  = build_system_prompt(focused)

    Every Chunk carries enriched metadata (row_count, columns, tags, timestamps).
    retrieve() injects column/row annotations inline so the LLM has richer grounding.
    """

    def __init__(self, schema_context: str):
        self._chunker        = Chunker()
        self._embedder       = TFIDFEmbedder()
        self._store          = VectorStore()
        self._qa_turn_count  = 0
        self._built_at       = _utc_now()
        self._build(schema_context)

    def _build(self, schema_context: str) -> None:
        all_chunks: List[Chunk] = []
        all_chunks.extend(self._chunker.chunk_schema(schema_context))
        all_chunks.extend(self._chunker.chunk_facts(_INSTACART_FACTS))
        self._embedder.fit([c.text for c in all_chunks])
        for chunk in all_chunks:
            self._store.add(chunk, self._embedder.transform(chunk.text))

    def index_qa(self, messages: List[dict]) -> None:
        """
        Index Q&A turns from chat history.  Call after each assistant reply.
        turn_offset ensures chunk_ids stay unique across calls.
        """
        qa_chunks = self._chunker.chunk_qa(messages, turn_offset=self._qa_turn_count)
        for chunk in qa_chunks:
            self._store.add(chunk, self._embedder.transform(chunk.text))
        self._qa_turn_count += len(qa_chunks)

    def retrieve(
        self,
        query: str,
        messages: Optional[List[dict]] = None,
        top_k: int = 4,
        include_metadata_summary: bool = False,
    ) -> str:
        """
        Returns a focused context string for the LLM system prompt.

        Enhancements over the base version:
          - query_tags boost chunks whose metadata.tags overlap the query.
          - Schema chunks are annotated inline with row count + column list.
          - Prior Q&A includes question/sql_snippet hints.
          - Optional metadata debug block (include_metadata_summary=True).
        """
        query_vec  = self._embedder.transform(query)
        query_tags = _extract_tags(query)

        all_facts = [
            c for c, _ in self._store.search(
                query_vec, top_k=50, source_filter=["fact"], query_tags=query_tags
            )
        ]
        schema_hits = self._store.search(
            query_vec, top_k=top_k, source_filter=["schema"], query_tags=query_tags
        )
        qa_hits = self._store.search(
            query_vec, top_k=1, source_filter=["qa"], query_tags=query_tags
        )

        parts: List[str] = []

        parts.append("=== CRITICAL FACTS ===")
        for chunk in all_facts:
            parts.append(f"• {chunk.text}")

        parts.append("\n=== RELEVANT SCHEMA ===")
        for chunk, score in schema_hits:
            parts.append(chunk.text)
            if chunk.row_count is not None:
                parts.append(f"  [rows: {chunk.row_count:,}]")
            if chunk.columns:
                col_summary = ", ".join(
                    f"{c['name']} ({c['type']}{'*' if c.get('pk') else ''})"
                    for c in chunk.columns[:10]
                )
                parts.append(f"  [columns: {col_summary}]")
            if chunk.tags:
                parts.append(f"  [tags: {', '.join(chunk.tags[:8])}]")

        if qa_hits and qa_hits[0][1] > 0.05:
            best_qa, _ = qa_hits[0]
            parts.append("\n=== SIMILAR PRIOR QUERY (for reference) ===")
            parts.append(best_qa.text)
            if best_qa.metadata.get("question"):
                parts.append(f"  [prior question: {best_qa.metadata['question'][:120]}]")
            if best_qa.metadata.get("sql_snippet"):
                parts.append(f"  [prior sql: {best_qa.metadata['sql_snippet'][:200]}]")

        if include_metadata_summary:
            s = self.metadata_summary()
            parts.append("\n=== RAG INDEX METADATA ===")
            parts.append(f"  built_at         : {s['built_at']}")
            parts.append(f"  total_chunks     : {s['total_chunks']}")
            parts.append(f"  by_source        : {s['by_source']}")
            parts.append(f"  vocab_terms      : {s['vocab_terms']}")
            parts.append(f"  indexed_tables   : {', '.join(s['indexed_tables'])}")
            parts.append(f"  total_tokens_est : {s['total_token_estimate']}")

        return "\n".join(parts)

    def metadata_summary(self) -> Dict[str, Any]:
        """Describe the current state of the RAG index (sidebar / debug)."""
        s = self._store.metadata_summary()
        s["vocab_terms"] = self._embedder.vocab_size
        s["built_at"] = self._built_at
        s["qa_turns_indexed"] = self._qa_turn_count
        return s

    @property
    def chunk_count(self) -> int:
        return len(self._store)
