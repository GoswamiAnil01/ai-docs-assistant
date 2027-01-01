import math
import re
from collections import Counter

from .chunker import chunk_text
from .models import DocumentChunk, DocumentIngest, DocumentSummary, SearchHit

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class InMemoryDocIndex:
    """In-memory chunk index supporting TF-IDF ranked retrieval with citations."""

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
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        all_chunks = [c for _title, chunks in self._docs.values() for c in chunks]
        if not all_chunks:
            return []

        doc_freq: Counter[str] = Counter()
        chunk_counters: list[tuple[DocumentChunk, Counter[str], int]] = []
        for chunk in all_chunks:
            toks = _tokenize(chunk.text)
            cnt = Counter(toks)
            chunk_counters.append((chunk, cnt, max(1, len(toks))))
            for term in cnt:
                doc_freq[term] += 1

        total_docs = len(all_chunks)
        q_set = set(q_tokens)
        hits: list[SearchHit] = []
        for chunk, cnt, length in chunk_counters:
            score = 0.0
            for term in q_set:
                tf = cnt.get(term, 0)
                if tf > 0:
                    idf = math.log((1 + total_docs) / (1 + doc_freq[term])) + 1.0
                    score += (tf / length) * idf
            if score > 0:
                hits.append(
                    SearchHit(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        title=chunk.title,
                        index=chunk.index,
                        score=round(score, 4),
                        snippet=chunk.text[:240],
                    )
                )

        hits.sort(key=lambda h: (-h.score, h.doc_id, h.index))
        return hits[:limit]
