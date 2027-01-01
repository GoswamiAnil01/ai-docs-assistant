import pytest
from fastapi.testclient import TestClient

from app.chunker import chunk_text
from app.main import create_app


def test_chunk_text_empty_and_overlap() -> None:
    assert chunk_text("   \n\t ") == []
    assert chunk_text("short text", chunk_size=50, overlap=10) == ["short text"]

    long_text = " ".join([f"word{i}" for i in range(60)])
    chunks = chunk_text(long_text, chunk_size=80, overlap=20)
    assert len(chunks) > 2
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_ingest_list_search_and_delete() -> None:
    client = TestClient(create_app())

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ingest = client.post(
        "/api/documents",
        json={
            "doc_id": "guide-1",
            "title": "FastAPI Deployment Guide",
            "content": "FastAPI apps run cleanly inside Docker containers with uvicorn workers and pytest checks.",
        },
    )
    assert ingest.status_code == 201
    assert ingest.json()["chunks_indexed"] >= 1

    docs = client.get("/api/documents")
    assert docs.status_code == 200
    assert docs.json()[0]["doc_id"] == "guide-1"

    hits = client.get("/api/search?q=docker%20uvicorn")
    assert hits.status_code == 200
    assert len(hits.json()) == 1
    assert hits.json()[0]["doc_id"] == "guide-1"
    assert hits.json()[0]["score"] > 0

    chunks = client.get("/api/documents/guide-1/chunks")
    assert chunks.status_code == 200
    assert len(chunks.json()) == 1

    assert client.delete("/api/documents/guide-1").status_code == 204
    assert client.get("/api/documents/guide-1/chunks").status_code == 404


def test_upload_markdown_and_reject_bad_ext() -> None:
    client = TestClient(create_app())

    ok = client.post(
        "/api/documents/upload",
        files={"file": ("fastapi_notes.md", b"# FastAPI Notes\nUse Pydantic schemas for validation.", "text/markdown")},
    )
    assert ok.status_code == 201
    assert ok.json()["doc_id"] == "fastapi_notes"

    hits = client.get("/api/search?q=pydantic")
    assert hits.status_code == 200
    assert hits.json()[0]["doc_id"] == "fastapi_notes"
    assert "Pydantic" in hits.json()[0]["snippet"]

    bad = client.post(
        "/api/documents/upload",
        files={"file": ("script.exe", b"binary", "application/octet-stream")},
    )
    assert bad.status_code == 415
