import re
import sqlite3
import threading
from pathlib import Path

from app.config import RAG_INDEX_PATH

_INDEX_LOCK = threading.RLock()
_CHUNK_SIZE = 1200
_CHUNK_OVERLAP = 160
_MAX_SEARCH_SNIPPETS = 12
_MAX_SNIPPETS_PER_FILE = 2
_MAX_EXCERPT_CHARS = 900
_STOP_WORDS = {
    "a", "an", "and", "at", "by", "for", "from", "in", "is", "it", "of",
    "on", "or", "the", "to", "was", "were", "with", "last", "week",
    "find", "search", "show", "get", "look", "looking", "locate", "where",
    "i", "me", "my", "mine", "you", "your", "please", "want", "need", "help",
    "s",
}

def _connect() -> sqlite3.Connection:
    Path(RAG_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(RAG_INDEX_PATH, timeout=10)


def ensure_index() -> None:
    with _INDEX_LOCK:
        connection = _connect()
        try:
            _create_index(connection)
        finally:
            connection.close()


def _create_index(connection: sqlite3.Connection) -> None:
    schema = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'file_chunks'"
    ).fetchone()
    rebuild = schema is not None and "porter unicode61" not in schema[0].casefold()
    connection.execute("BEGIN")
    try:
        if rebuild:
            connection.execute(
                "CREATE TEMP TABLE file_chunks_rebuild AS "
                "SELECT file_id, chunk_index, content FROM file_chunks"
            )
            connection.execute("DROP TABLE file_chunks")

        connection.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS file_chunks
            USING fts5(
                file_id UNINDEXED,
                chunk_index UNINDEXED,
                content,
                tokenize='porter unicode61'
            )
            """
        )
        if rebuild:
            connection.execute(
                """
                INSERT INTO file_chunks (file_id, chunk_index, content)
                SELECT file_id, chunk_index, content FROM file_chunks_rebuild
                """
            )
            connection.execute("DROP TABLE file_chunks_rebuild")
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def query_terms(query: str) -> list[str]:
    terms = re.findall(r"[\w]+", query.casefold(), flags=re.UNICODE)
    expanded_terms = []
    for term in terms:
        if term in _STOP_WORDS:
            continue
        expanded_terms.append(term)
    return list(dict.fromkeys(expanded_terms))


def chunk_text(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + _CHUNK_SIZE, len(normalized))
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(normalized):
            break
        start = end - _CHUNK_OVERLAP
    return chunks


def index_document(file_id: int, text: str) -> int:
    chunks = chunk_text(text)
    ensure_index()
    with _INDEX_LOCK:
        connection = _connect()
        try:
            with connection:
                connection.execute(
                    "DELETE FROM file_chunks WHERE file_id = ?",
                    (str(file_id),),
                )
                connection.executemany(
                    "INSERT INTO file_chunks (file_id, chunk_index, content) VALUES (?, ?, ?)",
                    [
                        (str(file_id), chunk_index, chunk)
                        for chunk_index, chunk in enumerate(chunks)
                    ],
                )
        finally:
            connection.close()
    return len(chunks)


def append_document(file_id: int, text: str) -> int:
    chunks = chunk_text(text)
    if not chunks:
        return 0

    ensure_index()
    with _INDEX_LOCK:
        connection = _connect()
        try:
            with connection:
                file_id_text = str(file_id)
                existing = {
                    row[0]
                    for row in connection.execute(
                        "SELECT content FROM file_chunks WHERE file_id = ?",
                        (file_id_text,),
                    )
                }
                new_chunks = [chunk for chunk in chunks if chunk not in existing]
                if not new_chunks:
                    return 0

                next_chunk_index = connection.execute(
                    """
                    SELECT COALESCE(MAX(CAST(chunk_index AS INTEGER)), -1) + 1
                    FROM file_chunks
                    WHERE file_id = ?
                    """,
                    (file_id_text,),
                ).fetchone()[0]
                connection.executemany(
                    "INSERT INTO file_chunks (file_id, chunk_index, content) VALUES (?, ?, ?)",
                    [
                        (file_id_text, next_chunk_index + offset, chunk)
                        for offset, chunk in enumerate(new_chunks)
                    ],
                )
        finally:
            connection.close()
    return len(new_chunks)


def remove_document(file_id: int) -> None:
    ensure_index()
    with _INDEX_LOCK:
        connection = _connect()
        try:
            with connection:
                connection.execute(
                    "DELETE FROM file_chunks WHERE file_id = ?",
                    (str(file_id),),
                )
        finally:
            connection.close()


def search_file_ids(query: str, limit: int = 50) -> list[int]:
    terms = query_terms(query)
    if not terms:
        return []

    match_query = " OR ".join(f'"{term}"' for term in terms)
    with _INDEX_LOCK:
        connection = _connect()
        try:
            _create_index(connection)
            rows = connection.execute(
                """
                WITH matching AS MATERIALIZED (
                    SELECT file_id, bm25(file_chunks) AS relevance
                    FROM file_chunks
                    WHERE file_chunks MATCH ?
                )
                SELECT file_id
                FROM matching
                GROUP BY file_id
                ORDER BY MIN(relevance), CAST(file_id AS INTEGER)
                LIMIT ?
                """,
                (match_query, limit),
            ).fetchall()
        finally:
            connection.close()

    return [int(file_id) for (file_id,) in rows]


def search_file_snippets(query: str) -> list[tuple[int, str]]:
    terms = query_terms(query)
    if not terms:
        return []

    match_query = " OR ".join(f'"{term}"' for term in terms)
    with _INDEX_LOCK:
        connection = _connect()
        try:
            _create_index(connection)
            rows = connection.execute(
                """
                WITH matching AS MATERIALIZED (
                    SELECT
                        file_id,
                        snippet(file_chunks, 2, '', '', '…', 80) AS excerpt,
                        bm25(file_chunks) AS score
                    FROM file_chunks
                    WHERE file_chunks MATCH ?
                ), ranked_snippets AS (
                    SELECT
                        file_id,
                        excerpt,
                        score,
                        ROW_NUMBER() OVER (
                            PARTITION BY file_id ORDER BY score
                        ) AS file_rank
                    FROM matching
                ), snippet_rows AS (
                    SELECT
                        file_id,
                        excerpt,
                        ROW_NUMBER() OVER (
                            ORDER BY score, CAST(file_id AS INTEGER)
                        ) AS position
                    FROM ranked_snippets
                    WHERE file_rank <= ?
                    ORDER BY score, CAST(file_id AS INTEGER)
                    LIMIT ?
                )
                SELECT file_id, excerpt
                FROM snippet_rows
                ORDER BY position
                """,
                (match_query, _MAX_SNIPPETS_PER_FILE, _MAX_SEARCH_SNIPPETS),
            ).fetchall()
        finally:
            connection.close()

    snippets: list[tuple[int, str]] = []
    for file_id, excerpt in rows:
        file_id = int(file_id)
        snippets.append((file_id, str(excerpt)[:_MAX_EXCERPT_CHARS]))

    return snippets