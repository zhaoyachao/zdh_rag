import uuid
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import UploadFile

from app.config import settings
from app.schemas import IngestResponse
from app.services.chroma_store import ChromaStore
from app.services.document_loader import DocumentLoader
from app.services.embedding_service import EmbeddingService
from app.services.text_splitter import TextSplitter
from app.utils.file_utils import validate_extension


class IngestService:
    def __init__(self, chroma_store: ChromaStore, embedding_service: EmbeddingService) -> None:
        self.chroma_store = chroma_store
        self.embedding_service = embedding_service

    async def ingest_file(self, file: UploadFile) -> IngestResponse:
        if not file.filename:
            raise ValueError("Uploaded file has no filename.")
        validate_extension(file.filename)

        suffix = Path(file.filename).suffix
        raw_bytes = await file.read()
        temp_path: str | None = None
        try:
            # On Windows, an opened NamedTemporaryFile cannot be reopened by another reader.
            with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(raw_bytes)
                temp_file.flush()
                temp_path = temp_file.name
            text = DocumentLoader.load_text(temp_path)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

        chunks = TextSplitter.split_text(text)
        if not chunks:
            raise ValueError("No readable text content found in document.")

        embeddings = self.embedding_service.embed_documents(chunks)
        document_id = str(uuid.uuid4())

        ids = [f"{document_id}_{idx}" for idx in range(len(chunks))]
        metadatas = [
            {
                "source": file.filename,
                "document_id": document_id,
                "chunk_index": idx,
            }
            for idx in range(len(chunks))
        ]

        self.chroma_store.add_documents(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )

        return IngestResponse(
            filename=file.filename,
            chunks=len(chunks),
            document_id=document_id,
            collection=settings.chroma_collection_name,
        )
