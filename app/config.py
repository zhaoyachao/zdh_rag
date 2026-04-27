from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RAG Data Processor"
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "documents"

    embedding_model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    local_embedding_model_path: str = "./models/embedding"
    prefer_local_model: bool = True
    huggingface_endpoint: str | None = Field(
        default="https://hf-mirror.com",
        validation_alias=AliasChoices("HUGGINGFACE_ENDPOINT", "HF_ENDPOINT"),
    )

    chunk_size: int = 800
    chunk_overlap: int = 100

    qwen_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("QWEN_API_KEY", "DASHSCOPE_API_KEY"),
    )
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model_name: str = "qwen-plus"
    qwen_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
