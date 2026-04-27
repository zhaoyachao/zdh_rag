from pathlib import Path

from pypdf import PdfReader


class DocumentLoader:
    TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "gb18030", "gbk", "cp936")

    @staticmethod
    def load_text(file_path: str) -> str:
        suffix = Path(file_path).suffix.lower()
        if suffix in {".txt", ".md"}:
            return DocumentLoader._load_plain_text(file_path)
        if suffix == ".pdf":
            return DocumentLoader._load_pdf(file_path)
        raise ValueError(f"Unsupported file type: {suffix}")

    @staticmethod
    def _load_plain_text(file_path: str) -> str:
        last_error: UnicodeDecodeError | None = None
        for encoding in DocumentLoader.TEXT_ENCODINGS:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError as exc:
                last_error = exc

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if not text and last_error:
            raise last_error
        return text

    @staticmethod
    def _load_pdf(file_path: str) -> str:
        reader = PdfReader(file_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
