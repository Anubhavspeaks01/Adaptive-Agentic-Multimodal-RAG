"""Text Embedding Models supporting BGE-M3 (MPS/CPU) and fast local deterministic fallback.

Provides high quality dense vectors for text blocks, tables, captions, and VLM figure descriptions.
"""

import hashlib
import logging
import os
from typing import List, Optional
import numpy as np

from retrieval.base import EmbeddingModel

logger = logging.getLogger(__name__)


def _resolve_device() -> str:
    """Select Apple Silicon MPS if available, else CUDA, else CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _allow_hf_download() -> bool:
    """Check whether HuggingFace downloads are allowed (respecting .env if not yet loaded)."""
    val = os.environ.get("ALLOW_HF_DOWNLOAD", "")
    if not val:
        try:
            from dotenv import load_dotenv
            load_dotenv(override=False)
            val = os.environ.get("ALLOW_HF_DOWNLOAD", "")
        except Exception:
            pass
    return val.lower() in ("1", "true", "yes")


class FastTextEmbeddingModel(EmbeddingModel):
    """Deterministic hashing-based dense text embedder for unit tests and offline fallback."""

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
            h = hashlib.sha256(word.encode("utf-8")).digest()
            idx1 = int.from_bytes(h[:4], "little") % self._dim
            idx2 = int.from_bytes(h[4:8], "little") % self._dim
            idx3 = int.from_bytes(h[8:12], "little") % self._dim
            sign = 1.0 if (h[12] % 2 == 0) else -1.0

            weight = 1.0 / (1.0 + 0.05 * i)
            vec[idx1] += sign * weight
            vec[idx2] += sign * 0.5 * weight
            vec[idx3] += sign * 0.25 * weight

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
    """Dense text embedding using SentenceTransformers (defaults to BAAI/bge-m3, MPS/CPU accelerated).

    Loads local cache first, downloads if ALLOW_HF_DOWNLOAD=1, and falls back to
    FastTextEmbeddingModel only when offline or disabled.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", dimension: int = 1024):
        self.model_name = model_name
        self._dim = dimension
        self._model = None
        self._initialized = False
        self._using_fallback = False
        self._fallback = FastTextEmbeddingModel(dimension=dimension)

    def _ensure_model_loaded(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        if os.environ.get("DISABLE_HF_DOWNLOAD", "").lower() in ("1", "true", "yes"):
            self._using_fallback = True
            logger.warning(f"DISABLE_HF_DOWNLOAD set; using FastTextEmbeddingModel fallback instead of '{self.model_name}'.")
            return

        try:
            from sentence_transformers import SentenceTransformer

            device = _resolve_device()
            try:
                self._model = SentenceTransformer(self.model_name, device=device, local_files_only=True)
                logger.info(f"Loaded local SentenceTransformer '{self.model_name}' on device='{device}'.")
            except Exception:
                if _allow_hf_download():
                    logger.info(f"Downloading SentenceTransformer '{self.model_name}' (device='{device}')...")
                    self._model = SentenceTransformer(self.model_name, device=device)
                else:
                    self._model = None
                    self._using_fallback = True
                    logger.warning(
                        f"'{self.model_name}' not cached locally and ALLOW_HF_DOWNLOAD!=1; "
                        f"falling back to FastTextEmbeddingModel (hash embeddings)."
                    )

            if self._model is not None:
                self._dim = self._model.get_sentence_embedding_dimension() or self._dim
                self._using_fallback = False
        except Exception as e:
            logger.warning(
                f"Could not load SentenceTransformer '{self.model_name}': {e}. "
                f"Using FastTextEmbeddingModel fallback."
            )
            self._model = None
            self._using_fallback = True

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def is_dense_active(self) -> bool:
        self._ensure_model_loaded()
        return self._model is not None

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        self._ensure_model_loaded()
        if self._model is not None:
            try:
                embeddings = self._model.encode(
                    texts,
                    batch_size=16,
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
