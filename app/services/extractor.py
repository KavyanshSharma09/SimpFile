import csv
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

MAX_EXTRACTED_CHARS = 1_000_000
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


class ExtractionError(RuntimeError):
    pass


class UnsupportedFileType(RuntimeError):
    pass


@dataclass(frozen=True)
class ExtractedText:
    text: str
    truncated: bool


def _cap_text(text: str) -> ExtractedText:
    if len(text) > MAX_EXTRACTED_CHARS:
        return ExtractedText(text=text[:MAX_EXTRACTED_CHARS], truncated=True)
    return ExtractedText(text=text, truncated=False)


def _extract_pdf(path: Path) -> ExtractedText:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ExtractionError("Password-protected PDFs cannot be indexed.")
        text_parts = []
        total_chars = 0
        pages = reader.pages
        truncated = False
        for page_number, page in enumerate(pages):
            page_text = page.extract_text() or ""
            remaining = MAX_EXTRACTED_CHARS - total_chars
            text_parts.append(page_text[:remaining])
            total_chars += min(len(page_text), remaining)
            if total_chars >= MAX_EXTRACTED_CHARS:
                truncated = len(page_text) > remaining or page_number < len(pages) - 1
                break
        return ExtractedText(text="\n".join(text_parts), truncated=truncated)
    except ExtractionError:
        raise
    except (OSError, PdfReadError, PdfStreamError, UnicodeError) as exc:
        raise ExtractionError(f"Could not read PDF text: {exc}") from exc


def _extract_docx(path: Path) -> ExtractedText:
    try:
        document = Document(str(path))
        parts = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            parts.extend(
                " ".join(cell.text for cell in row.cells)
                for row in table.rows
            )
        return _cap_text("\n".join(parts))
    except (BadZipFile, KeyError, OSError, PackageNotFoundError, ValueError) as exc:
        raise ExtractionError(f"Could not read DOCX text: {exc}") from exc


def _extract_csv(path: Path) -> ExtractedText:
    try:
        rows = []
        total_chars = 0
        truncated = False
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.reader(file):
                row_text = f"{' '.join(cell for cell in row if cell)}\n"
                remaining = MAX_EXTRACTED_CHARS - total_chars
                if remaining <= 0:
                    truncated = True
                    break
                rows.append(row_text[:remaining])
                total_chars += min(len(row_text), remaining)
                if len(row_text) > remaining:
                    truncated = True
                    break
        return ExtractedText(text="".join(rows), truncated=truncated)
    except (csv.Error, OSError, UnicodeError) as exc:
        raise ExtractionError(f"Could not read CSV text: {exc}") from exc


def extract_text(path: Path) -> ExtractedText:
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"Text indexing is not supported for {extension or 'this file type'}.")

    if extension == ".pdf":
        return _extract_pdf(path)
    elif extension == ".docx":
        return _extract_docx(path)
    elif extension == ".csv":
        return _extract_csv(path)
    else:
        try:
            with path.open("r", encoding="utf-8-sig") as file:
                text = file.read(MAX_EXTRACTED_CHARS + 1)
        except (OSError, UnicodeError) as exc:
            raise ExtractionError(f"Could not read text file: {exc}") from exc

    return _cap_text(text)