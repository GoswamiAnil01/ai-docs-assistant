from pydantic import BaseModel, Field


class DocumentIngest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=160)
    content: str = Field(..., min_length=1)


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    index: int
    text: str


class IngestResponse(BaseModel):
    doc_id: str
    title: str
    chunks_indexed: int


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    chunk_count: int


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    index: int
    score: float
    snippet: str
