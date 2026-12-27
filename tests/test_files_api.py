import asyncio
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from docx import Document
from fastapi.testclient import TestClient
from google import genai

from app import ai_lookup, main, store
from app.schemas import LookupMatch, LookupResult
from app.services import indexer


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(store, "LOG_PATH", tmp_path / "log.json")
    monkeypatch.setattr(indexer, "RAG_INDEX_PATH", tmp_path / "rag.sqlite3")
    monkeypatch.setattr(ai_lookup, "GEMINI_API_KEY", None)
    with TestClient(main.app) as test_client:
        yield test_client


def test_uploads_preserve_distinct_files_and_download_contents(client):
    first = client.post(
        "/upload",
        files={"file": ("../../receipt.pdf", b"first receipt", "application/pdf")},
        data={"note": "tax receipt"},
    )
    second = client.post(
        "/upload",
        files={"file": ("receipt.pdf", b"second receipt", "application/pdf")},
    )

    assert first.status_code == 201
    assert second.status_code == 201
    first_record = first.json()
    second_record = second.json()
    assert first_record["filename"] == "receipt.pdf"
    assert first_record["stored_name"] != second_record["stored_name"]
    assert first_record["index_status"] == "failed"
    assert second_record["index_status"] == "failed"

    first_download = client.get(f"/files/{first_record['id']}/download")
    second_download = client.get(f"/files/{second_record['id']}/download")
    assert first_download.content == b"first receipt"
    assert second_download.content == b"second receipt"


def test_list_filters_and_lookup_returns_hydrated_metadata(client):
    uploaded = client.post(
        "/upload",
        files={"file": ("tax-receipt.pdf", b"document", "application/pdf")},
        data={"note": "2026 quarterly payment"},
    )
    assert uploaded.status_code == 201

    filtered = client.get("/files", params={"ext": "pdf", "sort_by": "filename"})
    assert [record["id"] for record in filtered.json()] == [uploaded.json()["id"]]
    assert client.get("/files", params={"ext": "txt"}).json() == []

    lookup = client.post("/lookup", json={"query": "tax receipt"})
    assert lookup.status_code == 200
    assert lookup.json()["matches"][0]["file"]["filename"] == "tax-receipt.pdf"
    assert "tax" in lookup.json()["matches"][0]["reason"].lower()


def test_date_filters_limit_file_list_and_context_lookup(client):
    first = client.post(
        "/upload",
        files={"file": ("older.pdf", b"older document", "application/pdf")},
        data={"note": "Asterion project invoice"},
    ).json()
    second = client.post(
        "/upload",
        files={"file": ("newer.pdf", b"newer document", "application/pdf")},
        data={"note": "Asterion project invoice"},
    ).json()
    records = store.load_log()
    for record in records:
        record["uploaded_at"] = (
            "2026-04-01T10:00:00+00:00" if record["id"] == first["id"]
            else "2026-04-03T10:00:00+00:00"
        )
    store.save_log(records)

    filtered = client.get(
        "/files",
        params={"date_from": "2026-04-02", "date_to": "2026-04-03"},
    )
    lookup = client.post(
        "/lookup",
        json={
            "query": "Asterion project invoice",
            "date_from": "2026-04-02",
            "date_to": "2026-04-03",
        },
    )

    assert [record["id"] for record in filtered.json()] == [second["id"]]
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [second["id"]]


def test_extension_filter_limits_lookup_candidates(client, monkeypatch):
    pdf_file = client.post(
        "/upload",
        files={"file": ("invoice.pdf", b"pdf contents", "application/pdf")},
        data={"note": "Asterion project invoice"},
    ).json()
    text_file = client.post(
        "/upload",
        files={"file": ("invoice.txt", b"plain text contents", "text/plain")},
        data={"note": "Asterion project invoice"},
    ).json()
    captured = {}

    async def select_filtered_file(_query, records, candidate_ids, _content_evidence):
        captured["records"] = records
        captured["candidate_ids"] = candidate_ids
        return LookupResult(
            matches=[LookupMatch(id=text_file["id"], reason="Matched extension-filtered file.")]
        )

    monkeypatch.setattr(main, "ai_lookup", select_filtered_file)
    lookup = client.post(
        "/lookup",
        json={"query": "Asterion invoice", "ext": "txt"},
    )

    assert lookup.status_code == 200
    assert [record["id"] for record in captured["records"]] == [text_file["id"]]
    assert captured["candidate_ids"] == [text_file["id"]]
    assert pdf_file["id"] not in captured["candidate_ids"]
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [text_file["id"]]


def test_reversed_date_filter_is_rejected(client):
    response = client.get(
        "/files",
        params={"date_from": "2026-04-04", "date_to": "2026-04-03"},
    )

    assert response.status_code == 422
    assert "date_from" in response.json()["detail"]


def test_text_uploads_are_locally_indexed_without_copying_text_to_log(client):
    source_text = "Project Asterion launch is scheduled for October."
    uploaded = client.post(
        "/upload",
        files={"file": ("meeting-notes.txt", source_text.encode(), "text/plain")},
        data={"note": "weekly discussion"},
    )
    record = uploaded.json()

    assert uploaded.status_code == 201
    assert record["index_status"] == "indexed"
    assert record["indexed_chunks"] == 1
    assert source_text not in store.LOG_PATH.read_text(encoding="utf-8")
    logged_record = store.load_log()[0]
    assert logged_record["filename"] == "meeting-notes.txt"
    assert logged_record["stored_name"] == record["stored_name"]
    assert logged_record["size_bytes"] == len(source_text.encode())
    assert logged_record["note"] == "weekly discussion"
    assert logged_record["index_status"] == "indexed"

    lookup = client.post("/lookup", json={"query": "Asterion launch October"})

    assert lookup.status_code == 200
    match = lookup.json()["matches"][0]
    assert match["file"]["id"] == record["id"]
    assert match["reason"] == "Matched text indexed on this device."


def test_lookup_supplies_relevant_indexed_text_to_gemini(client, monkeypatch):
    source_text = "The Asterion launch review is scheduled for Thursday morning."
    uploaded = client.post(
        "/upload",
        files={"file": ("review.txt", source_text.encode(), "text/plain")},
    )
    record = uploaded.json()
    captured = {}

    async def select_from_content(query, records, candidate_ids, content_evidence):
        captured["query"] = query
        captured["records"] = records
        captured["candidate_ids"] = candidate_ids
        captured["content_evidence"] = content_evidence
        return LookupResult(
            matches=[LookupMatch(id=record["id"], reason="Matched indexed file content.")]
        )

    monkeypatch.setattr(main, "ai_lookup", select_from_content)
    lookup = client.post("/lookup", json={"query": "Asterion Thursday review"})

    assert lookup.status_code == 200
    assert lookup.json()["matches"][0]["file"]["id"] == record["id"]
    assert record["id"] in captured["candidate_ids"]
    assert any(source_text in item["excerpt"] for item in captured["content_evidence"])


def test_docx_text_is_extracted_and_retrievable_locally(client):
    document = Document()
    document.add_paragraph("Project Atlas renewal is scheduled for Thursday.")
    content = BytesIO()
    document.save(content)

    uploaded = client.post(
        "/upload",
        files={
            "file": (
                "planning.docx",
                content.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    record = uploaded.json()
    lookup = client.post("/lookup", json={"query": "Atlas renewal Thursday"})

    assert uploaded.status_code == 201
    assert record["index_status"] == "indexed"
    assert record["indexed_chunks"] == 1
    assert lookup.status_code == 200
    assert lookup.json()["matches"][0]["file"]["id"] == record["id"]


def test_local_search_returns_distinct_files_not_matching_chunks(client):
    indexer.index_document(1, "needle " * 15_000)
    indexer.index_document(2, "needle")

    assert set(indexer.search_file_ids("needle", limit=2)) == {1, 2}


def test_local_rag_results_survive_a_gemini_failure(client, monkeypatch):
    uploaded = client.post(
        "/upload",
        files={
            "file": (
                "meeting-notes.txt",
                b"Project Borealis review is on Thursday.",
                "text/plain",
            )
        },
    )
    file_id = uploaded.json()["id"]

    async def unavailable(_query, _records, _candidate_ids, _content_evidence):
        del _query, _records, _candidate_ids, _content_evidence
        raise ai_lookup.LookupServiceError("Gemini request timed out")

    monkeypatch.setattr(main, "ai_lookup", unavailable)
    lookup = client.post("/lookup", json={"query": "Borealis Thursday review"})

    assert lookup.status_code == 200
    assert lookup.json()["matches"][0]["file"]["id"] == file_id
    assert "Gemini unavailable" in lookup.json()["warning"]


def test_empty_local_results_survive_a_gemini_failure(client, monkeypatch):
    async def unavailable(_query, _records, _candidate_ids, _content_evidence):
        raise AssertionError("Gemini should not run without eligible local evidence")

    monkeypatch.setattr(main, "ai_lookup", unavailable)
    lookup = client.post("/lookup", json={"query": "no indexed match"})

    assert lookup.status_code == 200
    assert lookup.json()["matches"] == []
    assert lookup.json()["warning"] is None


def test_candidate_set_includes_matching_filename_and_note(client, monkeypatch):
    uploaded = client.post(
        "/upload",
        files={"file": ("invoice.pdf", b"unindexed document", "application/pdf")},
        data={"note": "Asterion project invoice"},
    ).json()
    captured = {}

    async def capture_candidates(_query, _records, candidate_ids, _content_evidence):
        captured["candidate_ids"] = candidate_ids
        return LookupResult()

    monkeypatch.setattr(main, "ai_lookup", capture_candidates)
    lookup = client.post("/lookup", json={"query": "Asterion invoice"})

    assert lookup.status_code == 200
    assert captured["candidate_ids"] == [uploaded["id"]]


def test_candidate_set_includes_matching_saved_image_description(client, monkeypatch):
    async def describe_image(_path, _extension):
        return "A red bicycle beside a lake under the evening sky."

    monkeypatch.setattr(main, "describe_image", describe_image)
    uploaded = client.post(
        "/upload",
        files={"file": ("IMG_2048.jpg", b"image bytes", "image/jpeg")},
    ).json()
    monkeypatch.setattr(main, "find_local_candidates", lambda _query, _records: [])
    monkeypatch.setattr(main, "find_local_evidence", lambda _query, _records: [])
    captured = {}

    async def capture_candidates(_query, _records, candidate_ids, _content_evidence):
        captured["candidate_ids"] = candidate_ids
        return LookupResult()

    monkeypatch.setattr(main, "ai_lookup", capture_candidates)
    lookup = client.post("/lookup", json={"query": "red bicycle beside lake"})

    assert lookup.status_code == 200
    assert uploaded["id"] in captured["candidate_ids"]


def test_photo_intent_adds_only_image_type_candidates(client, monkeypatch):
    photo = client.post(
        "/upload",
        files={"file": ("IMG_2048.jpg", b"photo bytes", "image/jpeg")},
    ).json()
    offer_letter = client.post(
        "/upload",
        files={"file": ("Offer letter.pdf", b"offer letter", "application/pdf")},
    ).json()
    captured = {}

    async def capture_candidates(_query, _records, candidate_ids, _content_evidence):
        captured["candidate_ids"] = candidate_ids
        return LookupResult()

    monkeypatch.setattr(main, "ai_lookup", capture_candidates)
    lookup = client.post("/lookup", json={"query": "find my photo"})

    assert lookup.status_code == 200
    assert photo["id"] in captured["candidate_ids"]
    assert offer_letter["id"] not in captured["candidate_ids"]


def test_metadata_matches_survive_a_gemini_failure(client, monkeypatch):
    uploaded = client.post(
        "/upload",
        files={"file": ("invoice.pdf", b"unindexed document", "application/pdf")},
        data={"note": "Asterion project invoice"},
    )
    file_id = uploaded.json()["id"]

    async def unavailable(_query, _records, _candidate_ids, _content_evidence):
        del _query, _records, _candidate_ids, _content_evidence
        raise ai_lookup.LookupServiceError("Gemini is temporarily unavailable")

    monkeypatch.setattr(main, "ai_lookup", unavailable)
    lookup = client.post("/lookup", json={"query": "Asterion invoice"})

    assert lookup.status_code == 200
    assert lookup.json()["matches"][0]["file"]["id"] == file_id
    assert "asterion" in lookup.json()["matches"][0]["reason"].lower()
    assert "Gemini unavailable" in lookup.json()["warning"]


def test_resume_lookup_finds_cv_filename_when_gemini_is_unavailable(client, monkeypatch):
    uploaded = client.post(
        "/upload",
        files={"file": ("Jane Doe CV.pdf", b"unindexed document", "application/pdf")},
    )
    file_id = uploaded.json()["id"]

    async def unavailable(_query, _records, _candidate_ids, _content_evidence):
        del _query, _records, _candidate_ids, _content_evidence
        raise ai_lookup.LookupServiceError("Gemini request timed out")

    monkeypatch.setattr(main, "ai_lookup", unavailable)
    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [file_id]


@pytest.mark.parametrize(
    "output_text",
    [
        '{"matches":[]}',
        "not valid JSON",
        '{"matches":[{"id":"not-an-id","reason":"invalid"}]}',
    ],
)
def test_resume_lookup_falls_back_when_gemini_output_is_unusable(
    client, monkeypatch, output_text
):
    uploaded = client.post(
        "/upload",
        files={"file": ("Jane Doe CV.pdf", b"unindexed document", "application/pdf")},
    )
    monkeypatch.setattr(ai_lookup, "GEMINI_API_KEY", "test-key")

    class FakeInteractions:
        async def create(self, **_kwargs):
            return SimpleNamespace(output_text=output_text)

    class FakeAsyncClient:
        interactions = FakeInteractions()

        async def __aenter__(self):
            return self

        async def __aexit__(self, _exc_type, _exc, _traceback):
            return False

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            del api_key, http_options
            self.aio = FakeAsyncClient()

        def close(self):
            pass

    monkeypatch.setattr(genai, "Client", FakeClient)
    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [uploaded.json()["id"]]


def test_resume_lookup_does_not_return_an_unrelated_offer_letter(client, monkeypatch):
    resume = client.post(
        "/upload",
        files={"file": ("Jane Doe CV.pdf", b"resume document", "application/pdf")},
    ).json()
    offer_letter = client.post(
        "/upload",
        files={"file": ("Offer letter.pdf", b"offer letter", "application/pdf")},
        data={"note": "Employment terms and compensation"},
    ).json()

    captured = {}

    async def select_offer_letter(_query, _records, candidate_ids, _content_evidence):
        captured["candidate_ids"] = candidate_ids
        return LookupResult(
            matches=[LookupMatch(id=offer_letter["id"], reason="Incorrectly selected document.")]
        )

    monkeypatch.setattr(main, "ai_lookup", select_offer_letter)
    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [resume["id"]]
    assert resume["id"] in captured["candidate_ids"]
    assert offer_letter["id"] not in captured["candidate_ids"]


def test_resume_lookup_uses_document_evidence_instead_of_offer_letter(client, monkeypatch):
    document = Document()
    document.add_paragraph("Curriculum vitae for a software engineer with Python experience.")
    content = BytesIO()
    document.save(content)
    resume = client.post(
        "/upload",
        files={
            "file": (
                "professional-profile.docx",
                content.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    ).json()
    offer_letter = client.post(
        "/upload",
        files={"file": ("Offer letter.pdf", b"offer letter", "application/pdf")},
    ).json()

    async def select_offer_letter(_query, _records, _candidate_ids, _content_evidence):
        return LookupResult(
            matches=[LookupMatch(id=offer_letter["id"], reason="Incorrectly selected document.")]
        )

    monkeypatch.setattr(main, "ai_lookup", select_offer_letter)
    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [resume["id"]]


def test_resume_lookup_ignores_offer_letter_that_says_employment_will_resume(
    client, monkeypatch
):
    resume_content = Document()
    resume_content.add_paragraph(
        "Curriculum vitae for a software engineer with Python experience."
    )
    resume_bytes = BytesIO()
    resume_content.save(resume_bytes)
    resume = client.post(
        "/upload",
        files={
            "file": (
                "professional-profile.docx",
                resume_bytes.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    ).json()
    offer_letter = client.post(
        "/upload",
        files={
            "file": (
                "Offer letter.txt",
                b"Your employment will resume on January 5.",
                "text/plain",
            )
        },
    ).json()

    captured = {}

    async def select_offer_letter(_query, _records, candidate_ids, _content_evidence):
        captured["candidate_ids"] = candidate_ids
        return LookupResult(
            matches=[LookupMatch(id=offer_letter["id"], reason="Incorrect document.")]
        )

    monkeypatch.setattr(main, "ai_lookup", select_offer_letter)
    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [resume["id"]]
    assert offer_letter["id"] not in captured["candidate_ids"]


def test_resume_lookup_searches_curriculum_vitae_document_content(client):
    document = Document()
    document.add_paragraph("Curriculum vitae for a software engineer with Python experience.")
    content = BytesIO()
    document.save(content)
    uploaded = client.post(
        "/upload",
        files={
            "file": (
                "professional-profile.docx",
                content.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert uploaded.status_code == 201
    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [uploaded.json()["id"]]


def test_resume_lookup_finds_generic_filename_with_resume_sections(client, monkeypatch):
    document = Document()
    document.add_paragraph("Jordan Smith")
    document.add_paragraph("Experience")
    document.add_paragraph("Software engineer at Northwind, 2021–2025")
    document.add_paragraph("Education")
    document.add_paragraph("B.S. Computer Science")
    document.add_paragraph("Skills")
    document.add_paragraph("Python, databases, and distributed systems")
    content = BytesIO()
    document.save(content)
    uploaded = client.post(
        "/upload",
        files={
            "file": (
                "Jordan-Smith-profile.docx",
                content.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    ).json()
    captured = {}

    async def select_candidate(_query, _records, candidate_ids, _content_evidence):
        captured["candidate_ids"] = candidate_ids
        return LookupResult(
            matches=[
                LookupMatch(id=file_id, reason="Resume sections match the request.")
                for file_id in candidate_ids
            ]
        )

    monkeypatch.setattr(main, "ai_lookup", select_candidate)
    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert lookup.status_code == 200
    assert uploaded["id"] in captured["candidate_ids"]
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [uploaded["id"]]


def test_photo_lookup_does_not_return_an_unrelated_offer_letter(client, monkeypatch):
    photo = client.post(
        "/upload",
        files={"file": ("IMG_2048.jpg", b"photo bytes", "image/jpeg")},
    ).json()
    offer_letter = client.post(
        "/upload",
        files={"file": ("Offer letter.pdf", b"offer letter", "application/pdf")},
        data={"note": "My employment offer letter"},
    ).json()

    async def select_unrelated_document(_query, _records, _candidate_ids, _content_evidence):
        return LookupResult(
            matches=[LookupMatch(id=offer_letter["id"], reason="Incorrectly selected document.")]
        )

    monkeypatch.setattr(main, "ai_lookup", select_unrelated_document)
    lookup = client.post("/lookup", json={"query": "find my photo"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [photo["id"]]


def test_local_fallback_ignores_search_filler_for_photo_query(client):
    client.post(
        "/upload",
        files={"file": ("Offer letter.pdf", b"offer letter", "application/pdf")},
        data={"note": "My employment offer letter"},
    )

    lookup = client.post("/lookup", json={"query": "find my photo"})

    assert lookup.status_code == 200
    assert lookup.json()["matches"] == []


def test_image_visual_description_is_indexed_for_search(client, monkeypatch):
    async def describe_image(_path, _extension):
        return "A red bicycle beside a lake under the evening sky."

    monkeypatch.setattr(main, "describe_image", describe_image)
    uploaded = client.post(
        "/upload",
        files={"file": ("IMG_2048.jpg", b"image bytes", "image/jpeg")},
    )

    assert uploaded.status_code == 201
    assert uploaded.json()["image_description"] == "A red bicycle beside a lake under the evening sky."
    assert uploaded.json()["index_status"] == "indexed"

    lookup = client.post("/lookup", json={"query": "find my photo of a red bicycle by the lake"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [uploaded.json()["id"]]


def test_image_caption_failure_does_not_fail_upload(client, monkeypatch):
    async def unavailable(_path, _extension):
        raise ai_lookup.LookupServiceError("temporary image analysis outage")

    monkeypatch.setattr(main, "describe_image", unavailable)
    uploaded = client.post(
        "/upload",
        files={"file": ("IMG_2048.jpg", b"image bytes", "image/jpeg")},
    )

    assert uploaded.status_code == 201
    assert uploaded.json()["image_description"] is None


def test_lookup_returns_a_downloadable_file_selected_from_the_json_log(client, monkeypatch):
    uploaded = client.post(
        "/upload",
        files={"file": ("project-plan.pdf", b"logged file contents", "application/pdf")},
        data={"note": "Asterion launch plan"},
    )
    record = uploaded.json()

    async def select_logged_file(_query, records, _candidate_ids, _content_evidence):
        assert records[0]["filename"] == "project-plan.pdf"
        assert records[0]["stored_name"] == record["stored_name"]
        return LookupResult(
            matches=[LookupMatch(id=record["id"], reason="Matched the file log note.")]
        )

    monkeypatch.setattr(main, "ai_lookup", select_logged_file)
    lookup = client.post("/lookup", json={"query": "Asterion launch plan"})

    assert lookup.status_code == 200
    assert lookup.json()["matches"][0]["file"]["id"] == record["id"]
    download = client.get(f"/files/{record['id']}/download")
    assert download.content == b"logged file contents"


def test_gemini_cannot_select_offer_letter_for_resume_query(client, monkeypatch):
    resume = client.post(
        "/upload",
        files={"file": ("Jane Doe CV.pdf", b"unindexed document", "application/pdf")},
    ).json()
    unrelated = client.post(
        "/upload",
        files={"file": ("offer-letter.pdf", b"unindexed document", "application/pdf")},
        data={"note": "Employment terms and compensation"},
    ).json()
    monkeypatch.setattr(ai_lookup, "GEMINI_API_KEY", "test-key")
    captured = {}

    class FakeInteractions:
        async def create(self, **kwargs):
            captured["input"] = kwargs["input"]
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "matches": [
                            {"id": unrelated["id"], "reason": "Incorrect file."}
                        ]
                    }
                )
            )

    class FakeAsyncClient:
        interactions = FakeInteractions()

        async def __aenter__(self):
            return self

        async def __aexit__(self, _exc_type, _exc, _traceback):
            return False

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            del api_key, http_options
            self.aio = FakeAsyncClient()

        def close(self):
            pass

    monkeypatch.setattr(genai, "Client", FakeClient)
    lookup = client.post("/lookup", json={"query": "find my resume"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [resume["id"]]
    assert "offer-letter.pdf" not in captured["input"]


def test_empty_log_is_treated_as_an_empty_index(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(store, "LOG_PATH", tmp_path / "log.json")
    monkeypatch.setattr(indexer, "RAG_INDEX_PATH", tmp_path / "rag.sqlite3")
    store.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    store.LOG_PATH.write_text("", encoding="utf-8")

    assert store.load_log() == []


def test_invalid_sort_parameters_are_rejected(client):
    response = client.get("/files", params={"sort_by": "stored_name"})

    assert response.status_code == 422
    assert "sort_by" in response.json()["detail"]


def test_root_and_static_routes_serve_the_desktop_ui(client):
    page = client.get("/")
    styles = client.get("/static/styles.css")
    script = client.get("/static/app.js")

    assert page.status_code == 200
    assert "Files, easy to find." in page.text
    assert styles.status_code == 200
    assert "--accent:" in styles.text
    assert script.status_code == 200
    assert '"/lookup"' in script.text
    assert 'id="date-from"' in page.text
    assert 'id="date-to"' in page.text
    assert "payload.date_from" in script.text
    assert "image uploads are sent to Gemini" in page.text
    assert 'id="reset-lookup"' in page.text
    assert 'data-view="find"' not in page.text
    assert 'class="date-filter-heading"' in page.text


def test_gemini_lookup_uses_a_low_cost_model_and_bounded_context(monkeypatch):
    captured = {}
    monkeypatch.setattr(ai_lookup, "GEMINI_API_KEY", "test-key")

    class FakeInteractions:
        async def create(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(
                output_text='{"matches":[{"id":7,"reason":"Matches the test note"}]}'
            )

    class FakeAsyncClient:
        interactions = FakeInteractions()

        async def __aenter__(self):
            return self

        async def __aexit__(self, _exc_type, _exc, _traceback):
            del _exc_type, _exc, _traceback
            return False

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            assert api_key == "test-key"
            captured["http_options"] = http_options
            self.aio = FakeAsyncClient()

        def close(self):
            pass

    monkeypatch.setattr(genai, "Client", FakeClient)
    records = [
        {
            "id": file_id,
            "filename": f"recent-{file_id}.pdf",
            "ext": ".pdf",
            "uploaded_at": "2026-12-26T10:00:00",
            "note": f"Unrelated note {file_id}",
        }
        for file_id in range(100, 50, -1)
    ]
    records.append(
        {
            "id": 7,
            "filename": "sample.pdf",
            "ext": ".pdf",
            "size_bytes": 4096,
            "created_at": "2026-12-25T10:00:00",
            "uploaded_at": "2026-12-26T10:00:00",
            "modified_at": "2026-12-25T10:00:00",
            "note": "sample note " + ("extra detail " * 100),
            "image_description": "A red bicycle beside a lake.",
            "index_status": "indexed",
            "indexed_chunks": 3,
        }
    )
    result = asyncio.run(
        ai_lookup.ai_lookup(
            "test note",
            records,
            [7],
            [
                {"id": 7, "excerpt": "document text from the indexed file"},
                {"id": 100, "excerpt": "unrelated file excerpt"},
            ],
        )
    )

    assert [match.id for match in result.matches] == [7]
    assert captured["request"]["model"] == "gemini-2.5-flash-lite"
    assert captured["request"]["response_format"]["mime_type"] == "application/json"
    assert "Evidence-backed candidate IDs: [7]" in captured["request"]["input"]
    assert "JSON file log:" in captured["request"]["input"]
    log_json = captured["request"]["input"].split("JSON file log: ", 1)[1].split(
        "\nRetrieved content excerpts:", 1
    )[0]
    compact_records = json.loads(log_json)
    assert [record["id"] for record in compact_records] == [7]
    assert compact_records[0]["id"] == 7
    assert len(compact_records[0]["note"]) <= 500
    assert compact_records[0]["image_description"] == "A red bicycle beside a lake."
    assert "size_bytes" not in captured["request"]["input"]
    assert "index_status" not in captured["request"]["input"]
    assert "indexed_chunks" not in captured["request"]["input"]
    assert "stored_name" not in captured["request"]["input"]
    assert '"excerpt": "document text from the indexed file"' in captured["request"]["input"]
    assert "recent-" not in captured["request"]["input"]
    assert "unrelated file excerpt" not in captured["request"]["input"]
    assert captured["http_options"].timeout == 30_000
    assert captured["http_options"].retry_options.attempts == 1
    assert ai_lookup._REQUEST_TIMEOUT_SECONDS == 30
    assert ai_lookup._TOTAL_TIMEOUT_SECONDS == 35


def test_describe_image_sends_image_bytes_to_gemini(monkeypatch, tmp_path):
    captured = {}
    image_bytes = b"local image bytes"
    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(image_bytes)
    monkeypatch.setattr(ai_lookup, "GEMINI_API_KEY", "test-key")

    class FakeInteractions:
        async def create(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(output_text="A red bicycle beside a lake.")

    class FakeAsyncClient:
        interactions = FakeInteractions()

        async def __aenter__(self):
            return self

        async def __aexit__(self, _exc_type, _exc, _traceback):
            del _exc_type, _exc, _traceback
            return False

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            assert api_key == "test-key"
            captured["http_options"] = http_options
            self.aio = FakeAsyncClient()

        def close(self):
            pass

    monkeypatch.setattr(genai, "Client", FakeClient)
    description = asyncio.run(ai_lookup.describe_image(image_path, ".jpg"))

    assert description == "A red bicycle beside a lake."
    image_input = captured["request"]["input"][1]
    assert image_input["type"] == "image"
    assert image_input["mime_type"] == "image/jpeg"
    assert base64.b64decode(image_input["data"]) == image_bytes


def test_gemini_lookup_uses_a_lite_model_after_primary_failure(monkeypatch):
    captured_models = []
    monkeypatch.setattr(ai_lookup, "GEMINI_API_KEY", "test-key")

    class FakeInteractions:
        async def create(self, **kwargs):
            captured_models.append(kwargs["model"])
            if len(captured_models) == 1:
                raise RuntimeError("temporary service unavailable")
            return SimpleNamespace(
                output_text='{"matches":[{"id":7,"reason":"Supported candidate"}]}'
            )

    class FakeAsyncClient:
        interactions = FakeInteractions()

        async def __aenter__(self):
            return self

        async def __aexit__(self, _exc_type, _exc, _traceback):
            del _exc_type, _exc, _traceback
            return False

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            del api_key, http_options
            self.aio = FakeAsyncClient()

        def close(self):
            pass

    monkeypatch.setattr(genai, "Client", FakeClient)
    result = asyncio.run(
        ai_lookup.ai_lookup(
            "test query",
            [{"id": 7, "filename": "sample.pdf", "ext": ".pdf", "uploaded_at": "2026-12-26"}],
            [7],
        )
    )

    assert [match.id for match in result.matches] == [7]
    assert captured_models == ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]


def test_gemini_lookup_skips_provider_when_file_log_is_empty(monkeypatch):
    monkeypatch.setattr(ai_lookup, "GEMINI_API_KEY", "test-key")

    def unexpected_client(**_kwargs):
        raise AssertionError("provider should not be called")

    monkeypatch.setattr(genai, "Client", unexpected_client)

    result = asyncio.run(ai_lookup.ai_lookup("test query", [], []))

    assert result.matches == []


@pytest.mark.parametrize(
    "query",
    ["find my marksheet", "find my mark sheet", "find my mark-sheet"],
)
def test_marksheet_query_matches_filename_evidence(client, query):
    marksheet = client.post(
        "/upload",
        files={"file": ("Class 12 Marksheet.pdf", b"unindexed", "application/pdf")},
    ).json()

    lookup = client.post("/lookup", json={"query": query})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [
        marksheet["id"]
    ]


def test_spaced_marksheet_query_finds_spaced_indexed_content(client):
    marksheet = client.post(
        "/upload",
        files={
            "file": (
                "semester-results.txt",
                b"University mark sheet: Physics 92, Chemistry 88",
                "text/plain",
            )
        },
    ).json()

    lookup = client.post("/lookup", json={"query": "find my mark sheet"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [
        marksheet["id"]
    ]


def test_lookup_matches_plural_document_terms_from_singular_query(client):
    academic_record = client.post(
        "/upload",
        files={
            "file": (
                "academic-results.txt",
                b"The 10th and 12th marksheets list subjects and final grades.",
                "text/plain",
            )
        },
    ).json()

    lookup = client.post("/lookup", json={"query": "marksheet"})

    assert lookup.status_code == 200
    assert [match["file"]["id"] for match in lookup.json()["matches"]] == [
        academic_record["id"]
    ]


def test_lookup_rebuilds_existing_index_for_word_form_matching(client):
    connection = indexer._connect()
    try:
        connection.execute(
            "CREATE VIRTUAL TABLE file_chunks USING fts5(file_id UNINDEXED, chunk_index UNINDEXED, content)"
        )
        connection.execute(
            "INSERT INTO file_chunks (file_id, chunk_index, content) VALUES (?, ?, ?)",
            ("17", 0, "annual invoice record"),
        )
        connection.commit()
    finally:
        connection.close()

    assert indexer.search_file_ids("invoices") == [17]


def test_marksheet_lookup_requires_evidence_and_respects_ai_ranking(client, monkeypatch):
    marksheets = []
    for filename in (
        "10th.pdf",
        "12th.pdf",
        "BTech marksheet.pdf",
    ):
        marksheets.append(
            client.post(
                "/upload",
                files={"file": (filename, b"unindexed", "application/pdf")},
            ).json()
        )
    unrelated = client.post(
        "/upload",
        files={"file": ("10th anniversary.pdf", b"unindexed", "application/pdf")},
    ).json()

    async def rank_one_candidate(_query, _records, candidate_ids, _content_evidence):
        assert candidate_ids == [marksheets[-1]["id"]]
        assert unrelated["id"] not in candidate_ids
        return LookupResult(
            matches=[LookupMatch(id=marksheets[-1]["id"], reason="Best match.")]
        )

    monkeypatch.setattr(main, "ai_lookup", rank_one_candidate)
    lookup = client.post("/lookup", json={"query": "marksheet"})

    assert lookup.status_code == 200
    matches = lookup.json()["matches"]
    assert [match["file"]["id"] for match in matches] == [marksheets[-1]["id"]]


def test_marksheet_without_matching_evidence_skips_ai(client, monkeypatch):
    for filename in ("10th.pdf", "12th.pdf"):
        client.post(
            "/upload",
            files={"file": (filename, b"unindexed", "application/pdf")},
        )

    async def unexpected_lookup(*_args):
        raise AssertionError("Gemini must not receive unsupported files")

    monkeypatch.setattr(main, "ai_lookup", unexpected_lookup)
    lookup = client.post("/lookup", json={"query": "marksheet"})

    assert lookup.status_code == 200
    assert lookup.json()["matches"] == []
