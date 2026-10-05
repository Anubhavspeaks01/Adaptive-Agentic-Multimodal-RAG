"""Text Embedding Models supporting BGE-M3 and fast local deterministic embedding.

Provides high quality dense vectors for text blocks, tables, and captions.
"""

import hashlib
import logging
import os
from typing import List, Optional
import numpy as np

from retrieval.base import EmbeddingModel

logger = logging.getLogger(__name__)


class FastTextEmbeddingModel(EmbeddingModel):
    """Deterministic hashing-based dense text embedder for testing and low-overhead environments.
    
    Generates consistent, unit-normalized dense vectors of specified dimension (default 1024)
    without requiring external model downloads. Semantic overlap in tokens produces higher dot product.
    """

    def __init__(self, dimension: int = 1024):
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_single(self, text: str) -> List[float]:
        if not text or not text.strip():
            return [0.0] * self._dim

        vec = np.zeros(self._dim, dtype=np.float32)
        words = text.lower().strip().split()
        for i, word in enumerate(words):
            # Generate deterministic feature positions via sha256
            h = hashlib.sha256(word.encode("utf-8")).digest()
            idx1 = int.from_bytes(h[:4], "little") % self._dim
            idx2 = int.from_bytes(h[4:8], "little") % self._dim
            idx3 = int.from_bytes(h[8:12], "little") % self._dim
            sign = 1.0 if (h[12] % 2 == 0) else -1.0
            
            weight = 1.0 / (1.0 + 0.05 * i)
            vec[idx1] += sign * weight
            vec[idx2] += sign * 0.5 * weight
            vec[idx3] += sign * 0.25 * weight

        # Global hash influence
        full_h = hashlib.sha256(text.encode("utf-8")).digest()
        for j in range(16):
            idx = int.from_bytes(full_h[j * 2 : (j + 1) * 2], "little") % self._dim
            vec[idx] += 0.1

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_single(text)


class BGEM3EmbeddingModel(EmbeddingModel):
    """BGE-M3 dense text embedding using SentenceTransformers.
    
    Defaults to BAAI/bge-m3 (1024-dim dense representation).
    Loads model lazily and falls back gracefully to FastTextEmbeddingModel if sentence-transformers
    weights are not yet downloaded or unavailable.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", dimension: int = 1024):
        self.model_name = model_name
        self._dim = dimension
        self._model = None
        self._initialized = False
        self._fallback = FastTextEmbeddingModel(dimension=dimension)

    def _ensure_model_loaded(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        # Check if explicitly disabled or in offline mode
        if os.environ.get("DISABLE_HF_DOWNLOAD", "").lower() in ("1", "true", "yes"):
            self._model = None
            return

        try:
            from sentence_transformers import SentenceTransformer
            # First attempt local files only to avoid long network blocking during startup/tests
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                # If not local and offline/test env, fall back to fast embedder unless allowed
                if os.environ.get("ALLOW_HF_DOWNLOAD", "").lower() in ("1", "true", "yes"):
                    self._model = SentenceTransformer(self.model_name)
                else:
                    self._model = None

            if self._model is not None:
                self._dim = self._model.get_sentence_embedding_dimension() or self._dim
        except Exception as e:
            logger.warning(
                f"Could not load SentenceTransformer '{self.model_name}': {e}. "
                f"Using FastTextEmbeddingModel."
            )
            self._model = None

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        self._ensure_model_loaded()
        if self._model is not None:
            try:
                embeddings = self._model.encode(
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return [e.tolist() for e in embeddings]
            except Exception as e:
                logger.warning(f"Error encoding documents with {self.model_name}: {e}. Using fallback.")
        return self._fallback.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        self._ensure_model_loaded()
        if self._model is not None:
            try:
                embedding = self._model.encode(
                    text,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return embedding.tolist()
            except Exception as e:
                logger.warning(f"Error encoding query with {self.model_name}: {e}. Using fallback.")
        return self._fallback.embed_query(text)


def get_text_embedding_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    dimension: int = 1024,
) -> EmbeddingModel:
    """Factory function for text embedding model instantiation."""
    if provider in ("fast", "mock", "hash"):
        return FastTextEmbeddingModel(dimension=dimension)
    
    target_model = model_name or "BAAI/bge-m3"
    return BGEM3EmbeddingModel(model_name=target_model, dimension=dimension)
