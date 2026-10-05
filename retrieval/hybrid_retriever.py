"""Hybrid Multimodal Retriever.

Combines dense vector search across text chunks, structured tables, visual layout charts,
and captions with Reciprocal Rank Fusion (RRF).
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.base import EmbeddingModel, Retriever, VectorStore
from retrieval.embeddings.text_embeddings import get_text_embedding_model
from retrieval.fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class HybridMultimodalRetriever(Retriever):
    """Executes hybrid multimodal retrieval over text, tables, and visual evidence with RRF."""

    def __init__(
        self,
        vector_store: VectorStore,
        text_embedding_model: Optional[EmbeddingModel] = None,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store
        self.text_embedding = text_embedding_model or get_text_embedding_model()
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        modalities: Optional[List[Union[ModalityType, str]]] = None,
        document_id: Optional[str] = None,
        target_pages: Optional[List[int]] = None,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Retrieve top-k relevant multimodal evidence units using multi-branch search and RRF."""
        if not query or not query.strip():
            return []

        query_vec = self.text_embedding.embed_query(query)

        # Default to querying across all major modalities if none specified
        if not modalities:
            target_modalities = [
                ModalityType.TEXT,
                ModalityType.TABLE,
                ModalityType.IMAGE,
                ModalityType.CAPTION,
            ]
        else:
            target_modalities = [
                m if isinstance(m, ModalityType) else ModalityType(m)
                for m in modalities
            ]

        # If only 1 modality is specified, do a direct search without RRF overhead
        if len(target_modalities) == 1:
            return self.vector_store.search(
                query_embedding=query_vec,
                top_k=top_k,
                modality=target_modalities[0],
                document_id=document_id,
                target_pages=target_pages,
            )

        # Multi-branch search across each modality
        ranked_branches: List[List[Tuple[CanonicalEvidence, float]]] = []
        for mod in target_modalities:
            branch_results = self.vector_store.search(
                query_embedding=query_vec,
                top_k=top_k * 2,  # Fetch more candidates for higher quality fusion
                modality=mod,
                document_id=document_id,
                target_pages=target_pages,
            )
            if branch_results:
                ranked_branches.append(branch_results)

        if not ranked_branches:
            # Fallback to unrestricted search if modality-specific branches returned nothing
            return self.vector_store.search(
                query_embedding=query_vec,
                top_k=top_k,
                document_id=document_id,
                target_pages=target_pages,
            )

        # Fuse branch rankings using Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(
            ranked_lists=ranked_branches,
            k=self.rrf_k,
            top_k=top_k,
        )

        return fused
