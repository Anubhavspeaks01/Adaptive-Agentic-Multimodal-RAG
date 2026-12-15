"""System configuration management using Pydantic Settings and YAML.

Provides a single source of truth for model names, paths, parameters,
and thresholds across all modules, including .env propagation for HF and Gemini APIs.
"""

from functools import lru_cache
import os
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
    table_strategy: str = "auto"
    enable_ocr: bool = True
    ocr_engine: str = "tesseract"
    enable_vlm_figure_captioning: bool = True


class EmbeddingConfig(BaseModel):
    provider: str = "sentence_transformers"
    model_name: str = "BAAI/bge-m3"
    dimension: int = 1024


class VisionEmbeddingConfig(BaseModel):
    model_name: str = "google/siglip-base-patch16-224"
    dimension: int = 768


class VectorStoreConfig(BaseModel):
    type: str = "faiss"
    path: str = "data/faiss_index"
    host: Optional[str] = "localhost"
    port: Optional[int] = 6333
    api_key: Optional[str] = None


class RetrievalConfig(BaseModel):
    top_k: int = 5
    rrf_k: int = 60
    reranker_enabled: bool = True
    reranker_model_name: str = "BAAI/bge-reranker-base"
    reranker_candidate_pool: int = 20
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vision_embedding: VisionEmbeddingConfig = Field(default_factory=VisionEmbeddingConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)


class GenerationConfig(BaseModel):
    provider: str = "gemini"
    model_name: str = "gemini-3.5-flash-lite"
    api_base: str = "http://localhost:8000/v1"
    api_key: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 2048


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
    crag_relevance_threshold: float = 0.35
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

    # Direct top-level overrides from environment variables / .env
    allow_hf_download: Optional[str] = None
    max_chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    enable_ocr_fallback: Optional[bool] = None
    enable_vlm_figure_captioning: Optional[bool] = None
    embedding_provider: Optional[str] = None
    embedding_model_name: Optional[str] = None
    embedding_dimension: Optional[int] = None
    vision_model_name: Optional[str] = None
    vision_dimension: Optional[int] = None
    use_reranker: Optional[bool] = None
    reranker_model_name: Optional[str] = None
    retrieval_top_k: Optional[int] = None
    gemini_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    vlm_provider: Optional[str] = None
    vlm_model_name: Optional[str] = None
    vlm_api_base: Optional[str] = None
    vlm_api_key: Optional[str] = None
    vector_store_type: Optional[str] = None
    faiss_index_path: Optional[str] = None
    max_verification_iterations: Optional[int] = None

    def apply_env_overrides(self) -> None:
        """Apply top-level environment variables to nested configs and export key flags."""
        if self.allow_hf_download is not None and "ALLOW_HF_DOWNLOAD" not in os.environ:
            os.environ["ALLOW_HF_DOWNLOAD"] = str(self.allow_hf_download)
        if self.gemini_api_key and "GEMINI_API_KEY" not in os.environ:
            os.environ["GEMINI_API_KEY"] = self.gemini_api_key
        if self.openai_api_key and "OPENAI_API_KEY" not in os.environ:
            os.environ["OPENAI_API_KEY"] = self.openai_api_key

        if self.max_chunk_size is not None:
            self.ingestion.max_chunk_size = self.max_chunk_size
        if self.chunk_overlap is not None:
            self.ingestion.chunk_overlap = self.chunk_overlap
        if self.enable_ocr_fallback is not None:
            self.ingestion.enable_ocr = self.enable_ocr_fallback
        if self.enable_vlm_figure_captioning is not None:
            self.ingestion.enable_vlm_figure_captioning = self.enable_vlm_figure_captioning

        if self.embedding_provider is not None:
            self.retrieval.embedding.provider = self.embedding_provider
        if self.embedding_model_name is not None:
            self.retrieval.embedding.model_name = self.embedding_model_name
        if self.embedding_dimension is not None:
            self.retrieval.embedding.dimension = self.embedding_dimension
        if self.vision_model_name is not None:
            self.retrieval.vision_embedding.model_name = self.vision_model_name
        if self.vision_dimension is not None:
            self.retrieval.vision_embedding.dimension = self.vision_dimension
        if self.use_reranker is not None:
            self.retrieval.reranker_enabled = self.use_reranker
        if self.reranker_model_name is not None:
            self.retrieval.reranker_model_name = self.reranker_model_name
        if self.retrieval_top_k is not None:
            self.retrieval.top_k = self.retrieval_top_k

        if self.vlm_provider is not None:
            self.generation.provider = self.vlm_provider
        if self.vlm_model_name is not None:
            self.generation.model_name = self.vlm_model_name
        if self.vlm_api_base is not None:
            self.generation.api_base = self.vlm_api_base
        if self.vlm_api_key is not None:
            self.generation.api_key = self.vlm_api_key
        elif self.gemini_api_key:
            self.generation.api_key = self.gemini_api_key

        if self.vector_store_type is not None:
            self.retrieval.vector_store.type = self.vector_store_type
        if self.faiss_index_path is not None:
            self.retrieval.vector_store.path = self.faiss_index_path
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
    # Load .env into os.environ via python-dotenv if present so libraries reading os.getenv see it
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except Exception:
        pass

    yaml_data = load_yaml_config()
    settings = Settings(**yaml_data)
    settings.apply_env_overrides()

    # Ensure path directories exist
    for path_str in [settings.paths.figures, settings.paths.extracted, settings.paths.uploads]:
        Path(path_str).mkdir(parents=True, exist_ok=True)

    return settings
