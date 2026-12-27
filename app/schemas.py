from pydantic import BaseModel, Field
from datetime import date
from typing import Literal, Optional


AiDescriptionStatus = Literal[
    "pending", "ready", "unavailable", "unsupported", "failed", "not_requested"
]


class FileRecord(BaseModel):
    id: int
    filename: str
    stored_name: str
    ext: str
    size_bytes: int
    created_at: str
    uploaded_at: str
    modified_at: str
    note: Optional[str] = None
    index_status: Literal[
        "indexed", "empty", "unsupported", "failed", "not_indexed"
    ] = "not_indexed"
    indexed_chunks: int = 0
    index_message: Optional[str] = None
    image_description: Optional[str] = None
    ai_description: Optional[str] = None
    ai_description_status: AiDescriptionStatus = "not_requested"
    ai_description_message: Optional[str] = None


class DeleteFilesRequest(BaseModel):
    file_ids: list[int] = Field(min_length=1)


class DeleteFilesResponse(BaseModel):
    deleted_ids: list[int]


class LookupRequest(BaseModel):
    query: str = Field(min_length=1)
    ext: Optional[str] = None
    date_from: Optional[date] = None
    date_to: Optional[date] = None


class LookupMatch(BaseModel):
    id: int
    reason: str


class LookupResult(BaseModel):
    matches: list[LookupMatch] = Field(default_factory=list)


class LookupResponseMatch(BaseModel):
    file: FileRecord
    reason: str


class LookupResponse(BaseModel):
    matches: list[LookupResponseMatch] = Field(default_factory=list)
    warning: Optional[str] = None
    