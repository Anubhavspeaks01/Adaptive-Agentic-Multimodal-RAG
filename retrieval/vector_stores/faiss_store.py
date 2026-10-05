"""FAISS Vector Store for Multimodal Evidence Storage and Nearest-Neighbor Retrieval.

Supports cosine similarity search, modality filtering, page-level routing,
and index persistence to disk.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.base import VectorStore

logger = logging.getLogger(__name__)


class FaissVectorStore(VectorStore):
    """Local high-performance FAISS Vector Store with pure-numpy compatibility fallback."""

    def __init__(self, dimension: int = 1024, index_name: str = "multimodal_index"):
        self.dimension = dimension
        self.index_name = index_name
        self.items: List[CanonicalEvidence] = []
        self._embeddings: Optional[np.ndarray] = None  # (N, D) float32
        self._faiss_index = None
        self._has_faiss = False
        self._init_faiss()

    def _init_faiss(self) -> None:
        try:
            import faiss
            # Inner Product index (with normalized vectors this is Cosine Similarity)
            self._faiss_index = faiss.IndexFlatIP(self.dimension)
            self._has_faiss = True
        except ImportError:
            logger.info("FAISS library not imported, using pure NumPy vectorized search.")
            self._has_faiss = False
            self._faiss_index = None

    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return (arr / norms).astype(np.float32)

    def count(self) -> int:
        return len(self.items)

    def clear(self) -> None:
        self.items = []
        self._embeddings = None
        if self._has_faiss and self._faiss_index is not None:
            self._faiss_index.reset()

    def delete_document(self, document_id: str) -> None:
        """Remove all evidence items and embeddings belonging to a specific document."""
        if not self.items:
            return
        keep_indices = [i for i, item in enumerate(self.items) if item.document_id != document_id]
        if len(keep_indices) == len(self.items):
            return
        self.items = [self.items[i] for i in keep_indices]
        if keep_indices and self._embeddings is not None:
            self._embeddings = self._embeddings[keep_indices]
        else:
            self._embeddings = None

        if self._has_faiss:
            self._init_faiss()
            if self._faiss_index is not None and self._embeddings is not None and len(self._embeddings) > 0:
                self._faiss_index.add(self._embeddings)

    def add_evidence(
        self,
        items: List[CanonicalEvidence],
        embeddings: Optional[List[List[float]]] = None,
    ) -> None:
        """Add evidence items and corresponding vector embeddings."""
        if not items:
            return

        if embeddings is None or len(embeddings) != len(items):
            raise ValueError("Embeddings matching the length of items must be provided.")

        vec_arr = np.array(embeddings, dtype=np.float32)
        if vec_arr.ndim != 2 or vec_arr.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected (*, {self.dimension}), got {vec_arr.shape}"
            )

        norm_vecs = self._normalize(vec_arr)

        if self._embeddings is None or len(self._embeddings) == 0:
            self._embeddings = norm_vecs
        else:
            self._embeddings = np.vstack([self._embeddings, norm_vecs])

        self.items.extend(items)

        if self._has_faiss and self._faiss_index is not None:
            self._faiss_index.add(norm_vecs)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        modality: Optional[Union[ModalityType, str]] = None,
        document_id: Optional[str] = None,
        target_pages: Optional[List[int]] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Search top-k nearest evidence items matching metadata and modality filters."""
        if not self.items or self._embeddings is None or len(self._embeddings) == 0:
            return []

        q_vec = np.array(query_embedding, dtype=np.float32).reshape(1, -1)
        if q_vec.shape[1] != self.dimension:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.dimension}, got {q_vec.shape[1]}"
            )
        q_norm = self._normalize(q_vec)[0]  # (D,)

        # Determine target modality string
        target_mod = modality.value if isinstance(modality, ModalityType) else modality

        # Pre-filter candidate indices based on criteria
        candidate_indices = []
        for idx, item in enumerate(self.items):
            if target_mod is not None:
                item_mod = item.modality.value if isinstance(item.modality, ModalityType) else str(item.modality)
                if item_mod != str(target_mod):
                    continue

            if document_id is not None and item.document_id != document_id:
                continue

            if target_pages is not None and len(target_pages) > 0 and item.page not in target_pages:
                continue

            if filter_metadata:
                match = True
                for k, v in filter_metadata.items():
                    if item.metadata.get(k) != v:
                        match = False
                        break
                if not match:
                    continue

            candidate_indices.append(idx)

        if not candidate_indices:
            return []

        # Vectorized dot products over candidate embeddings
        cand_embeds = self._embeddings[candidate_indices]  # (C, D)
        scores = np.dot(cand_embeds, q_norm)  # (C,)

        # Sort descending
        sorted_order = np.argsort(-scores)[:top_k]

        results: List[Tuple[CanonicalEvidence, float]] = []
        for rank_idx in sorted_order:
            orig_idx = candidate_indices[rank_idx]
            sim_score = float(scores[rank_idx])
            results.append((self.items[orig_idx], sim_score))

        return results

    def save(self, path: str) -> None:
        """Persist index and evidence items to disk."""
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        items_json = [item.model_dump() for item in self.items]
        with open(save_dir / f"{self.index_name}_items.json", "w", encoding="utf-8") as f:
            json.dump(items_json, f, indent=2)

        if self._embeddings is not None:
            np.save(str(save_dir / f"{self.index_name}_embeddings.npy"), self._embeddings)

        if self._has_faiss and self._faiss_index is not None:
            try:
                import faiss
                faiss.write_index(self._faiss_index, str(save_dir / f"{self.index_name}.faiss"))
            except Exception as e:
                logger.warning(f"Failed to write FAISS binary index: {e}")

    def load(self, path: str) -> None:
        """Load index and evidence items from disk."""
        load_dir = Path(path)
        items_path = load_dir / f"{self.index_name}_items.json"
        embeds_path = load_dir / f"{self.index_name}_embeddings.npy"
        faiss_path = load_dir / f"{self.index_name}.faiss"

        if not items_path.is_file():
            raise FileNotFoundError(f"Items metadata file not found at {items_path}")

        with open(items_path, "r", encoding="utf-8") as f:
            raw_items = json.load(f)
        self.items = [CanonicalEvidence.model_validate(item) for item in raw_items]

        if embeds_path.is_file():
            self._embeddings = np.load(str(embeds_path))

        if self._has_faiss and faiss_path.is_file():
            try:
                import faiss
                self._faiss_index = faiss.read_index(str(faiss_path))
            except Exception as e:
                logger.warning(f"Could not load FAISS binary index, recreating: {e}")
                if self._embeddings is not None:
                    self._init_faiss()
                    if self._faiss_index is not None:
                        self._faiss_index.add(self._embeddings)
        elif self._has_faiss and self._embeddings is not None:
            self._init_faiss()
            if self._faiss_index is not None:
                self._faiss_index.add(self._embeddings)
