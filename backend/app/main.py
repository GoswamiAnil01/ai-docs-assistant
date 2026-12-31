from fastapi import FastAPI, HTTPException, Query

from .index import InMemoryDocIndex
from .models import (
    DocumentChunk,
    DocumentIngest,
    DocumentSummary,
    IngestResponse,
    SearchHit,
)


def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Docs Assistant API",
        version="0.1.0",
        description="Document chunking, in-memory indexing, and citation search API.",
    )
    index = InMemoryDocIndex()

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "ai-docs-assistant"}

    @app.post("/api/documents", response_model=IngestResponse, status_code=201)
    def ingest_document(payload: DocumentIngest) -> IngestResponse:
        count = index.ingest(payload)
        if count == 0:
            raise HTTPException(status_code=400, detail="Document content is empty")
        return IngestResponse(
            doc_id=payload.doc_id,
            title=payload.title.strip(),
            chunks_indexed=count,
        )

    @app.get("/api/documents", response_model=list[DocumentSummary])
    def list_documents() -> list[DocumentSummary]:
        return index.list_documents()

    @app.get("/api/documents/{doc_id}/chunks", response_model=list[DocumentChunk])
    def get_document_chunks(doc_id: str) -> list[DocumentChunk]:
        chunks = index.get_chunks(doc_id)
        if chunks is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return chunks

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str) -> None:
        if not index.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")

    @app.get("/api/search", response_model=list[SearchHit])
    def search_documents(
        q: str = Query(..., min_length=1),
        limit: int = Query(default=5, ge=1, le=20),
    ) -> list[SearchHit]:
        return index.search(q, limit=limit)

    return app


app = create_app()
