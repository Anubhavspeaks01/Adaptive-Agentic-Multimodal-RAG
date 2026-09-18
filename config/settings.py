"""System configuration management using Pydantic Settings and YAML.

Provides a single source of truth for model names, paths, parameters,
and thresholds across all modules.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestionConfig(BaseModel):
    max_chunk_size: int = 500
    chunk_overlap: int = 50
    min_image_width: int = 80
    min_image_height: int = 80
    render_dpi: int = 150
    table_strategy: str = "native"
    enable_ocr: bool = False
    ocr_engine: str = "tesseract"


class EmbeddingConfig(BaseModel):
    provider: str = "sentence_transformers"
    model_name: str = "BAAI/bge-m3"
    dimension: int = 1024


class VectorStoreConfig(BaseModel):
    type: str = "faiss"
    path: str = "data/faiss_index"
    host: Optional[str] = "localhost"
    port: Optional[int] = 6333
    api_key: Optional[str] = None


class RetrievalConfig(BaseModel):
    top_k: int = 5
    rrf_k: int = 60
    reranker_enabled: bool = False
    reranker_model_name: str = "BAAI/bge-reranker-base"
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)


class GenerationConfig(BaseModel):
    provider: str = "openai_compatible"
    model_name: str = "Qwen3-VL-8B-Instruct"
    api_base: str = "http://localhost:8000/v1"
    api_key: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 1500


class ScoringWeights(BaseModel):
    w1_retrieval: float = 0.20
    w2_supported: float = 0.40
    w3_contradicted: float = 0.30
    w4_consistency: float = 0.10


class Thresholds(BaseModel):
    critical: float = 0.80
    low: float = 0.50


class VerificationConfig(BaseModel):
    max_iterations: int = 3
    sufficiency_threshold: float = 0.75
    scoring_weights: ScoringWeights = Field(default_factory=ScoringWeights)
    thresholds: Thresholds = Field(default_factory=Thresholds)


class PathConfig(BaseModel):
    figures: str = "data/figures"
    extracted: str = "data/extracted"
    uploads: str = "data/uploads"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
    )

    environment: str = "development"
    log_level: str = "INFO"

    # Module settings
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    paths: PathConfig = Field(default_factory=PathConfig)

    # Direct top-level overrides from environment variables
    max_chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    embedding_model_name: Optional[str] = None
    vlm_model_name: Optional[str] = None
    vector_store_type: Optional[str] = None
    max_verification_iterations: Optional[int] = None

    def apply_env_overrides(self) -> None:
        """Apply top-level environment variables to nested configs if set."""
        if self.max_chunk_size is not None:
            self.ingestion.max_chunk_size = self.max_chunk_size
        if self.chunk_overlap is not None:
            self.ingestion.chunk_overlap = self.chunk_overlap
        if self.embedding_model_name is not None:
            self.retrieval.embedding.model_name = self.embedding_model_name
        if self.vlm_model_name is not None:
            self.generation.model_name = self.vlm_model_name
        if self.vector_store_type is not None:
            self.retrieval.vector_store.type = self.vector_store_type
        if self.max_verification_iterations is not None:
            self.verification.max_iterations = self.max_verification_iterations


def load_yaml_config(yaml_path: str = "config/config.yaml") -> Dict[str, Any]:
    path = Path(yaml_path)
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    yaml_data = load_yaml_config()
    settings = Settings(**yaml_data)
    settings.apply_env_overrides()

    # Ensure path directories exist
    for path_str in [settings.paths.figures, settings.paths.extracted, settings.paths.uploads]:
        Path(path_str).mkdir(parents=True, exist_ok=True)

    return settings
