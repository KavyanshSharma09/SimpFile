from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.ai_lookup import (
    GeminiNotConfiguredError,
    LookupServiceError,
    UnsupportedDescriptionError,
    ai_lookup,
    build_candidate_ids,
    describe_file,
    fallback_lookup,
    restrict_visual_results,
)
from app.schemas import (
    DeleteFilesRequest,
    DeleteFilesResponse,
    FileRecord,
    LookupRequest,
    LookupResponse,
    LookupResponseMatch,
    LookupResult,
)
from app.services.search import find_local_candidates, find_local_evidence
from app.store import (
    ensure_storage,
    delete_files as delete_stored_files,
    get_file,
    get_upload_path,
    list_files,
    save_and_index_upload,
    save_ai_description,
    set_ai_description_status,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_storage()
    yield


app = FastAPI(title="SimpFile", lifespan=lifespan)
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def desktop_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/upload", response_model=FileRecord, status_code=201)
async def upload_file(
    file: Annotated[UploadFile, File()],
    note: Annotated[str | None, Form()] = None,
) -> FileRecord:
    record = save_and_index_upload(file, note)
    try:
        description = await describe_file(get_upload_path(record))
    except GeminiNotConfiguredError as exc:
        return set_ai_description_status(record.id, "unavailable", str(exc))
    except UnsupportedDescriptionError as exc:
        return set_ai_description_status(record.id, "unsupported", str(exc))
    except LookupServiceError as exc:
        return set_ai_description_status(record.id, "failed", str(exc))
    return save_ai_description(record.id, description)


@app.get("/files", response_model=list[FileRecord])
def get_files(
    sort_by: str = Query(default="uploaded_at"),
    order: str = Query(default="desc"),
    ext: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> list[FileRecord]:
    try:
        return list_files(sort_by, order, ext, date_from, date_to)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/files/{file_id}", response_model=FileRecord)
def get_file_details(file_id: int) -> FileRecord:
    record = get_file(file_id)
    if record is None:
        raise HTTPException(status_code=404, detail="File not found")
    return record


@app.delete("/files", response_model=DeleteFilesResponse)
def delete_files(request: DeleteFilesRequest) -> DeleteFilesResponse:
    try:
        deleted_ids = delete_stored_files(request.file_ids)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return DeleteFilesResponse(deleted_ids=deleted_ids)


@app.get("/files/{file_id}/download")
def download_file(file_id: int) -> FileResponse:
    record = get_file(file_id)
    if record is None:
        raise HTTPException(status_code=404, detail="File not found")
    try:
        path = get_upload_path(record)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail="Stored file path is invalid") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Stored file is missing")
    return FileResponse(path, filename=record.filename, media_type="application/octet-stream")


@app.post("/lookup", response_model=LookupResponse)
async def lookup_files(request: LookupRequest) -> LookupResponse:
    try:
        records = list_files(
            sort_by="uploaded_at",
            order="desc",
            ext=request.ext,
            date_from=request.date_from,
            date_to=request.date_to,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raw_records = [record.model_dump() for record in records]
    indexed_candidate_ids = find_local_candidates(request.query, raw_records)
    content_evidence = find_local_evidence(request.query, raw_records)
    candidate_ids = build_candidate_ids(
        request.query,
        raw_records,
        indexed_candidate_ids,
        content_evidence,
    )
    warning = None
    if raw_records:
        try:
            result = await ai_lookup(request.query, raw_records, candidate_ids)
        except LookupServiceError as exc:
            result = fallback_lookup(
                request.query,
                raw_records,
                indexed_candidate_ids,
                allowed_ids=set(candidate_ids),
            )
            warning = f"Gemini unavailable; results are limited to local matches. {exc}"
    else:
        result = LookupResult()

    result = restrict_visual_results(request.query, raw_records, result, candidate_ids)
    records_by_id = {record.id: record for record in records}
    hydrated_matches = [
        LookupResponseMatch(file=records_by_id[match.id], reason=match.reason)
        for match in result.matches
        if match.id in records_by_id
    ]
    return LookupResponse(matches=hydrated_matches, warning=warning)