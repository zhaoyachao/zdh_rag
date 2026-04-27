from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.schemas import SearchRequest, SearchResponse, SearchResultItem
from app.services.chroma_store import ChromaStore
from app.services.embedding_service import EmbeddingService
from app.services.ingest_service import IngestService
from app.services.qwen_service import QwenService

app = FastAPI(title=settings.app_name)
WEB_INDEX_PATH = Path(__file__).resolve().parent.parent / "web" / "index.html"
WEB_SEARCH_PATH = Path(__file__).resolve().parent.parent / "web" / "search.html"

embedding_service = EmbeddingService()
chroma_store = ChromaStore()
ingest_service = IngestService(
    chroma_store=chroma_store,
    embedding_service=embedding_service,
)
qwen_service = QwenService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB_INDEX_PATH)


@app.get("/search-page")
def search_page() -> FileResponse:
    return FileResponse(WEB_SEARCH_PATH)


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    try:
        return await ingest_service.ingest_file(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Ingest failed: {exc}") from exc


@app.post("/search", response_model=SearchResponse)
def search(payload: SearchRequest):
    try:
        query_embedding = embedding_service.embed_query(payload.query)
        raw = chroma_store.query(query_embedding=query_embedding, n_results=payload.top_k)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc

    ids = raw.get("ids", [[]])[0]
    docs = raw.get("documents", [[]])[0]
    metas = raw.get("metadatas", [[]])[0]
    distances = raw.get("distances", [[]])[0]

    results: list[SearchResultItem] = []
    for item_id, text, metadata, distance in zip(ids, docs, metas, distances):
        score = 1.0 - float(distance)
        source = metadata.get("source", "unknown") if metadata else "unknown"
        results.append(
            SearchResultItem(
                id=item_id,
                text=text,
                score=score,
                source=source,
            )
        )

    try:
        answer = qwen_service.answer(payload.query, results)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Qwen answer generation failed: {exc}") from exc

    return SearchResponse(query=payload.query, answer=answer, results=results)
