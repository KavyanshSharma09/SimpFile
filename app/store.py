import json
import os
import re
import threading
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from fastapi import UploadFile

from app.config import LOG_PATH, UPLOAD_DIR
from app.schemas import AiDescriptionStatus, FileRecord
from app.services.extractor import (
    ExtractionError,
    UnsupportedFileType,
    extract_text,
)
from app.services.indexer import append_document, index_document, remove_document

_LOG_LOCK = threading.RLock()
_CHUNK_SIZE = 1024 * 1024


def ensure_storage() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_log() -> list[dict[str, Any]]:
    ensure_storage()
    if not LOG_PATH.exists():
        return []

    with _LOG_LOCK, LOG_PATH.open("r", encoding="utf-8") as log_file:
        contents = log_file.read()
        if not contents.strip():
            return []
        records = json.loads(contents)

    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError(f"{LOG_PATH} must contain a JSON array of file records")
    return records


def save_log(records: list[dict[str, Any]]) -> None:
    ensure_storage()
    with _LOG_LOCK:
        temporary_path = LOG_PATH.with_name(f"{LOG_PATH.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary_path.open("w", encoding="utf-8") as log_file:
                json.dump(records, log_file, indent=2, ensure_ascii=False)
                log_file.write("\n")
            os.replace(temporary_path, LOG_PATH)
        finally:
            temporary_path.unlink(missing_ok=True)


def scrape_file_stats(path: Path) -> dict[str, Any]:
    stats = path.stat()
    return {
        "size_bytes": stats.st_size,
        "created_at": datetime.fromtimestamp(stats.st_ctime).isoformat(),
        "modified_at": datetime.fromtimestamp(stats.st_mtime).isoformat(),
    }


def _safe_filename(filename: str | None) -> str:
    cleaned = (filename or "").replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[\x00-\x1f<>:\"|?*]", "_", cleaned).strip(" .")
    if not cleaned:
        return "upload"
    return cleaned[:180]


def save_and_index_upload(upload_file: UploadFile, note: str | None = None) -> FileRecord:
    ensure_storage()
    filename = _safe_filename(upload_file.filename)
    stored_name = f"{uuid.uuid4().hex}_{filename}"
    destination = UPLOAD_DIR / stored_name

    try:
        with destination.open("xb") as saved_file:
            while chunk := upload_file.file.read(_CHUNK_SIZE):
                saved_file.write(chunk)

        stats = scrape_file_stats(destination)
        index_status = "indexed"
        index_message = None
        extracted_text = ""
        truncated = False
        try:
            extracted = extract_text(destination)
            extracted_text = extracted.text
            truncated = extracted.truncated
            if not extracted_text.strip():
                index_status = "empty"
                index_message = "No selectable text was found."
            elif truncated:
                index_message = "Only the first 1,000,000 characters were indexed."
        except UnsupportedFileType as exc:
            index_status = "unsupported"
            index_message = str(exc)
        except ExtractionError as exc:
            index_status = "failed"
            index_message = str(exc)

        with _LOG_LOCK:
            records = load_log()
            next_id = max((int(record.get("id", 0)) for record in records), default=0) + 1
            try:
                if index_status == "indexed":
                    indexed_chunks = index_document(next_id, extracted_text)
                else:
                    remove_document(next_id)
                    indexed_chunks = 0

                record = FileRecord(
                    id=next_id,
                    filename=filename,
                    stored_name=stored_name,
                    ext=Path(filename).suffix.lower(),
                    uploaded_at=datetime.now().astimezone().isoformat(),
                    note=note.strip() if note and note.strip() else None,
                    index_status=index_status,
                    indexed_chunks=indexed_chunks,
                    index_message=index_message,
                    ai_description_status="pending",
                    **stats,
                )
                records.append(record.model_dump())
                save_log(records)
            except Exception:
                remove_document(next_id)
                raise
        return record
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def set_ai_description_status(
    file_id: int,
    status: AiDescriptionStatus,
    message: str | None = None,
) -> FileRecord:
    with _LOG_LOCK:
        records = load_log()
        for record in records:
            if int(record.get("id", 0)) == file_id:
                record["ai_description_status"] = status
                record["ai_description_message"] = message
                save_log(records)
                return FileRecord.model_validate(record)
    raise ValueError(f"File {file_id} was not found in the upload log")


def save_ai_description(file_id: int, description: str) -> FileRecord:
    normalized_description = description.strip()
    if not normalized_description:
        raise ValueError("AI description cannot be empty")

    with _LOG_LOCK:
        records = load_log()
        record = next(
            (item for item in records if int(item.get("id", 0)) == file_id),
            None,
        )
        if record is None:
            raise ValueError(f"File {file_id} was not found in the upload log")

        record["ai_description"] = normalized_description
        record["ai_description_status"] = "pending"
        record["ai_description_message"] = None
        save_log(records)

        try:
            added_chunks = append_document(file_id, normalized_description)
        except Exception as exc:
            record["ai_description_status"] = "failed"
            record["ai_description_message"] = (
                f"Description saved, but local indexing failed: {exc}"
            )
            save_log(records)
            return FileRecord.model_validate(record)

        record["ai_description_status"] = "ready"
        record["indexed_chunks"] = int(record.get("indexed_chunks", 0)) + added_chunks
        if record.get("index_status") != "indexed":
            record["index_status"] = "indexed"
            record["index_message"] = "Gemini description added to local search."
        save_log(records)
        return FileRecord.model_validate(record)


def save_image_description(file_id: int, description: str) -> FileRecord:
    return save_ai_description(file_id, description)


def _record_datetime(record: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(record["uploaded_at"])


def list_files(
    sort_by: str = "uploaded_at",
    order: str = "desc",
    ext: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> list[FileRecord]:
    if sort_by not in {"uploaded_at", "filename", "size_bytes"}:
        raise ValueError("sort_by must be uploaded_at, filename, or size_bytes")
    if order not in {"asc", "desc"}:
        raise ValueError("order must be asc or desc")
    if date_from and date_to and date_from > date_to:
        raise ValueError("date_from must be on or before date_to")

    normalized_ext = ext.lower() if ext else None
    if normalized_ext and not normalized_ext.startswith("."):
        normalized_ext = f".{normalized_ext}"

    records = [FileRecord.model_validate(record) for record in load_log()]
    if normalized_ext:
        records = [record for record in records if record.ext.lower() == normalized_ext]
    if date_from:
        records = [
            record for record in records if _record_datetime(record.model_dump()).date() >= date_from
        ]
    if date_to:
        records = [
            record for record in records if _record_datetime(record.model_dump()).date() <= date_to
        ]

    if sort_by == "uploaded_at":
        key = lambda record: _record_datetime(record.model_dump()).timestamp()
    elif sort_by == "filename":
        key = lambda record: record.filename.casefold()
    else:
        key = lambda record: record.size_bytes
    return sorted(records, key=key, reverse=order == "desc")


def get_file(file_id: int) -> FileRecord | None:
    for record in load_log():
        parsed_record = FileRecord.model_validate(record)
        if parsed_record.id == file_id:
            return parsed_record
    return None


def get_upload_path(record: FileRecord) -> Path:
    if Path(record.stored_name).name != record.stored_name:
        raise ValueError("Stored file name is invalid")
    upload_root = UPLOAD_DIR.resolve()
    path = (UPLOAD_DIR / record.stored_name).resolve()
    if path.parent != upload_root:
        raise ValueError("Stored file path is outside the upload directory")
    return path


def delete_files(file_ids: list[int]) -> list[int]:
    requested_ids = list(dict.fromkeys(file_ids))
    with _LOG_LOCK:
        records = load_log()
        records_by_id = {int(record["id"]): record for record in records}
        missing_ids = [file_id for file_id in requested_ids if file_id not in records_by_id]
        if missing_ids:
            raise FileNotFoundError(
                f"File IDs not found: {', '.join(map(str, missing_ids))}"
            )

        staged_files: list[tuple[Path, Path]] = []
        try:
            for file_id in requested_ids:
                record = FileRecord.model_validate(records_by_id[file_id])
                path = get_upload_path(record)
                try:
                    path.stat()
                except FileNotFoundError:
                    continue
                staged_path = path.with_name(
                    f".{path.name}.{uuid.uuid4().hex}.deleting"
                )
                os.replace(path, staged_path)
                staged_files.append((path, staged_path))

            deleted_id_set = set(requested_ids)
            save_log(
                [
                    record
                    for record in records
                    if int(record["id"]) not in deleted_id_set
                ]
            )
        except Exception:
            for original_path, staged_path in reversed(staged_files):
                if staged_path.exists():
                    os.replace(staged_path, original_path)
            raise

        try:
            for file_id in requested_ids:
                remove_document(file_id)
        finally:
            for _, staged_path in staged_files:
                staged_path.unlink(missing_ok=True)

    return requested_ids
