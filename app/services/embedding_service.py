import hashlib
import math
import os
from pathlib import Path

from app.config import settings

if settings.huggingface_endpoint:
    os.environ.setdefault("HF_ENDPOINT", settings.huggingface_endpoint)

from sentence_transformers import SentenceTransformer


class EmbeddingService:
    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None
        self._use_local_fallback = False
        self._fallback_dim = 384

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = self._load_model_with_priority()
            if self._model is None:
                self._use_local_fallback = True
        return self._model

    def _load_model_with_priority(self) -> SentenceTransformer | None:
        local_path = Path(settings.local_embedding_model_path)

        # 1) Prefer a local model directory first.
        if settings.prefer_local_model and local_path.exists():
            try:
                return SentenceTransformer(str(local_path), local_files_only=True)
            except Exception:
                pass

        # 2) Try model name from local cache only (no network).
        try:
            return SentenceTransformer(settings.embedding_model_name, local_files_only=True)
        except Exception:
            pass

        # 3) Fall back to online download/load.
        try:
            return SentenceTransformer(settings.embedding_model_name)
        except Exception:
            return None

    def _embed_local(self, text: str) -> list[float]:
        vector = [0.0] * self._fallback_dim
        tokens = text.lower().split()
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for i in range(0, len(digest), 4):
                bucket = int.from_bytes(digest[i : i + 4], "little") % self._fallback_dim
                vector[bucket] += 1.0

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector

    def _embed_with_fallback(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        if self._use_local_fallback or model is None:
            return [self._embed_local(text) for text in texts]

        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_with_fallback(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._embed_with_fallback([query])[0]
