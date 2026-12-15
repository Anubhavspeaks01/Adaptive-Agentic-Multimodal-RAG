"""Multimodal and text embedding models."""

from retrieval.base import EmbeddingModel, MultimodalEmbeddingModel
from retrieval.embeddings.text_embeddings import (
    BGEM3EmbeddingModel,
    FastTextEmbeddingModel,
    get_text_embedding_model,
)
from retrieval.embeddings.multimodal_embeddings import (
    DualMultimodalEmbedder,
    FastVisualEmbeddingModel,
    SigLIPEmbeddingModel,
    get_visual_embedding_model,
)

__all__ = [
    "EmbeddingModel",
    "MultimodalEmbeddingModel",
    "BGEM3EmbeddingModel",
    "FastTextEmbeddingModel",
    "get_text_embedding_model",
    "FastVisualEmbeddingModel",
    "SigLIPEmbeddingModel",
    "get_visual_embedding_model",
    "DualMultimodalEmbedder",
]
