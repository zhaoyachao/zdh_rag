from app.config import settings


class TextSplitter:
    @staticmethod
    def split_text(text: str) -> list[str]:
        normalized = " ".join(text.split())
        if not normalized:
            return []

        chunk_size = settings.chunk_size
        chunk_overlap = settings.chunk_overlap
        step = max(1, chunk_size - chunk_overlap)

        chunks: list[str] = []
        start = 0
        text_length = len(normalized)
        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunks.append(normalized[start:end])
            if end == text_length:
                break
            start += step

        return chunks
