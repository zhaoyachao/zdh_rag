from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    filename: str
    chunks: int
    document_id: str
    collection: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResultItem(BaseModel):
    id: str
    text: str
    score: float
    source: str


class SearchResponse(BaseModel):
    query: str
    answer: str | None = None
    results: list[SearchResultItem]
