import re

from .chunker import chunk_text
from .models import DocumentChunk, DocumentIngest, DocumentSummary, SearchHit

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class InMemoryDocIndex:
    """Simple in-memory chunk index supporting fast keyword-overlap retrieval."""

    def __init__(self, chunk_size: int = 500, overlap: int = 80) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._docs: dict[str, tuple[str, list[DocumentChunk]]] = {}

    def ingest(self, payload: DocumentIngest) -> int:
        pieces = chunk_text(payload.content, self.chunk_size, self.overlap)
        chunks = [
            DocumentChunk(
                chunk_id=f"{payload.doc_id}:{idx}",
                doc_id=payload.doc_id,
                title=payload.title.strip(),
                index=idx,
                text=piece,
            )
            for idx, piece in enumerate(pieces)
        ]
        self._docs[payload.doc_id] = (payload.title.strip(), chunks)
        return len(chunks)

    def list_documents(self) -> list[DocumentSummary]:
        return [
            DocumentSummary(doc_id=doc_id, title=title, chunk_count=len(chunks))
            for doc_id, (title, chunks) in self._docs.items()
        ]

    def get_chunks(self, doc_id: str) -> list[DocumentChunk] | None:
        entry = self._docs.get(doc_id)
        return entry[1] if entry is not None else None

    def delete_document(self, doc_id: str) -> bool:
        return self._docs.pop(doc_id, None) is not None

    def search(self, query: str, limit: int = 5) -> list[SearchHit]:
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []

        hits: list[SearchHit] = []
        for _title, chunks in self._docs.values():
            for chunk in chunks:
                c_tokens = set(_tokenize(chunk.text))
                overlap_score = len(q_tokens & c_tokens)
                if overlap_score > 0:
                    hits.append(
                        SearchHit(
                            chunk_id=chunk.chunk_id,
                            doc_id=chunk.doc_id,
                            title=chunk.title,
                            index=chunk.index,
                            score=overlap_score,
                            snippet=chunk.text[:240],
                        )
                    )
        hits.sort(key=lambda h: (-h.score, h.doc_id, h.index))
        return hits[:limit]
