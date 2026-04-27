from pathlib import Path


ALLOWED_EXTENSIONS = {".txt", ".pdf", ".md"}


def validate_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {suffix}. Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
