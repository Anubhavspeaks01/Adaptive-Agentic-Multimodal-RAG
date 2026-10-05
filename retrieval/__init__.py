"""Retrieval, Embedding, and Vector Storage Module for Adaptive Agentic Multimodal RAG."""

from retrieval.base import (
    EmbeddingModel,
    MultimodalEmbeddingModel,
    Retriever,
    VectorStore,
)
from retrieval.embeddings import (
    BGEM3EmbeddingModel,
    DualMultimodalEmbedder,
    FastTextEmbeddingModel,
    FastVisualEmbeddingModel,
    SigLIPEmbeddingModel,
    get_text_embedding_model,
)
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.hybrid_retriever import HybridMultimodalRetriever
from retrieval.indexer import MultimodalIndexer
from retrieval.vector_stores import FaissVectorStore, QdrantVectorStore

__all__ = [
    "EmbeddingModel",
    "MultimodalEmbeddingModel",
    "VectorStore",
    "Retriever",
    "BGEM3EmbeddingModel",
    "FastTextEmbeddingModel",
    "FastVisualEmbeddingModel",
    "SigLIPEmbeddingModel",
    "DualMultimodalEmbedder",
    "get_text_embedding_model",
    "FaissVectorStore",
    "QdrantVectorStore",
    "reciprocal_rank_fusion",
    "HybridMultimodalRetriever",
    "MultimodalIndexer",
]
