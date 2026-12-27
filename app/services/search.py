from collections.abc import Mapping, Sequence
from typing import Any

from app.services.indexer import search_file_ids, search_file_snippets


def find_local_candidates(query: str, records: Sequence[Mapping[str, Any]]) -> list[int]:
    available_ids = {int(record["id"]) for record in records}
    return [file_id for file_id in search_file_ids(query) if file_id in available_ids]


def find_local_evidence(
    query: str,
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, int | str]]:
    available_ids = {int(record["id"]) for record in records}
    return [
        {"id": file_id, "excerpt": excerpt}
        for file_id, excerpt in search_file_snippets(query)
        if file_id in available_ids
    ]