"""Abstract interfaces for Embedding Models, Vector Stores, and Retrievers.

Ensures plug-and-play swappability between BGE-M3, OpenAI, SigLIP, FAISS, Qdrant, etc.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
from ingestion.schemas import CanonicalEvidence, ModalityType


class EmbeddingModel(ABC):
    """Abstract interface for dense text embedding models."""

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of text strings into vector representations."""
        pass

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embed a single search query."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return vector dimension."""
        pass


class MultimodalEmbeddingModel(ABC):
    """Abstract interface for image/visual and dual multimodal embedding models."""

    @abstractmethod
    def embed_images(self, image_paths: List[str]) -> List[List[float]]:
        """Embed a list of image file paths into vector representations."""
        pass

    @abstractmethod
    def embed_image_and_text(
        self, image_path: Optional[str], text: Optional[str]
    ) -> Dict[str, List[float]]:
        """Return dual embeddings: visual layout vector and text vector."""
        pass

    @property
    @abstractmethod
    def visual_dimension(self) -> int:
        """Return visual vector dimension."""
        pass


class VectorStore(ABC):
    """Abstract interface for dense and multimodal vector stores."""

    @abstractmethod
    def add_evidence(
        self,
        items: List[CanonicalEvidence],
        embeddings: Optional[List[List[float]]] = None,
    ) -> None:
        """Add canonical evidence items along with precomputed or generated embeddings."""
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        modality: Optional[Union[ModalityType, str]] = None,
        document_id: Optional[str] = None,
        target_pages: Optional[List[int]] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Search top-k nearest evidence items with similarity scores."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return number of indexed items."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all stored vectors and items."""
        pass

    @abstractmethod
    def delete_document(self, document_id: str) -> None:
        """Remove all vectors and evidence items belonging to a specific document."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist index and metadata to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load index and metadata from disk."""
        pass


class Retriever(ABC):
    """Abstract interface for query-to-evidence retrievers."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        modalities: Optional[List[Union[ModalityType, str]]] = None,
        document_id: Optional[str] = None,
        target_pages: Optional[List[int]] = None,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Retrieve relevant multimodal evidence given a query."""
        pass
