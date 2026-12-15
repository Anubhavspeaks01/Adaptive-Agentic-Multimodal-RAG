"""Hybrid Multimodal Retriever.

Combines:
1. Dense semantic search (BGE-M3) over text, tables, captions, and VLM figure descriptions
2. Cross-modal visual search (SigLIP text-to-image) over extracted figures/charts
3. BM25 lexical search over the full eligible document pool
4. Reciprocal Rank Fusion (RRF) across active channels
5. Cross-Encoder reranking (BGE-Reranker) for precision optimization
"""

import logging
from typing import Dict, List, Optional, Set, Tuple, Union
from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.base import EmbeddingModel, MultimodalEmbeddingModel, Retriever, VectorStore
from retrieval.bm25 import BM25Retriever
from retrieval.embeddings.text_embeddings import get_text_embedding_model
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class HybridMultimodalRetriever(Retriever):
    """Executes hybrid multimodal retrieval with dense + SigLIP visual + BM25 + RRF + Reranker."""

    def __init__(
        self,
        vector_store: VectorStore,
        text_embedding_model: Optional[EmbeddingModel] = None,
        rrf_k: int = 60,
        visual_store: Optional[VectorStore] = None,
        visual_embedding_model: Optional[MultimodalEmbeddingModel] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        reranker_candidate_pool: int = 20,
    ):
        self.vector_store = vector_store
        self.text_embedding = text_embedding_model or get_text_embedding_model()
        self.rrf_k = rrf_k
        self.visual_store = visual_store
        self.visual_embedding = visual_embedding_model
        self.reranker = reranker
        self.reranker_candidate_pool = reranker_candidate_pool
        self.bm25 = BM25Retriever()

    def _collect_corpus_items(
        self,
        dense_results: List[Tuple[CanonicalEvidence, float]],
        visual_results: List[Tuple[CanonicalEvidence, float]],
        target_modalities: Optional[List[ModalityType]],
        document_id: Optional[str],
        target_pages: Optional[List[int]],
    ) -> List[CanonicalEvidence]:
        """Gather full eligible corpus pool for BM25 lexical scoring."""
        candidate_items: List[CanonicalEvidence] = []
        seen_ids: Set[str] = set()

        for it, _ in dense_results + visual_results:
            if it.evidence_id not in seen_ids:
                candidate_items.append(it)
                seen_ids.add(it.evidence_id)

        # Pull from FAISS .items or Qdrant get_items()
        store_items = getattr(self.vector_store, "items", None)
        if store_items is None and hasattr(self.vector_store, "get_items"):
            store_items = self.vector_store.get_items(document_id=document_id)

        for it in store_items or []:
            if document_id and it.document_id != document_id:
                continue
            if target_pages and it.page not in target_pages:
                continue
            if target_modalities and it.modality not in target_modalities:
                continue
            if it.evidence_id not in seen_ids:
                candidate_items.append(it)
                seen_ids.add(it.evidence_id)

        return candidate_items

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        modalities: Optional[List[Union[ModalityType, str]]] = None,
        document_id: Optional[str] = None,
        target_pages: Optional[List[int]] = None,
        use_bm25: bool = True,
        use_visual: bool = True,
        use_reranker: Optional[bool] = None,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Retrieve top-k relevant multimodal evidence units with configurable ablation toggles."""
        if not query or not query.strip():
            return []

        query_vec = self.text_embedding.embed_query(query)

        target_modalities: Optional[List[ModalityType]] = None
        if modalities:
            target_modalities = [
                m if isinstance(m, ModalityType) else ModalityType(m)
                for m in modalities
            ]

        pool_k = max(top_k * 5, self.reranker_candidate_pool, 20)

        # 1. Dense semantic search (text, table, caption, VLM figure description)
        if target_modalities and len(target_modalities) == 1:
            dense_results = self.vector_store.search(
                query_embedding=query_vec,
                top_k=pool_k,
                modality=target_modalities[0],
                document_id=document_id,
                target_pages=target_pages,
            )
        else:
            dense_results = self.vector_store.search(
                query_embedding=query_vec,
                top_k=pool_k,
                document_id=document_id,
                target_pages=target_pages,
            )
            if target_modalities:
                dense_results = [
                    (it, s) for it, s in dense_results
                    if it.modality in target_modalities
                ]

        # 2. Cross-modal visual search (SigLIP text -> image embeddings)
        visual_results: List[Tuple[CanonicalEvidence, float]] = []
        wants_visual = (
            target_modalities is None
            or ModalityType.IMAGE in target_modalities
            or ModalityType.CAPTION in target_modalities
        )
        if (
            use_visual
            and wants_visual
            and self.visual_store is not None
            and self.visual_embedding is not None
            and self.visual_store.count() > 0
            and hasattr(self.visual_embedding, "embed_text_queries")
        ):
            try:
                vis_q_vec = self.visual_embedding.embed_text_queries([query])[0]
                visual_results = self.visual_store.search(
                    query_embedding=vis_q_vec,
                    top_k=max(top_k * 2, 10),
                    document_id=document_id,
                    target_pages=target_pages,
                )
            except Exception as e:
                logger.warning(f"Visual SigLIP search failed: {e}")

        # 3. BM25 lexical search across full eligible pool
        bm25_results: List[Tuple[CanonicalEvidence, float]] = []
        candidate_items = self._collect_corpus_items(
            dense_results, visual_results, target_modalities, document_id, target_pages
        )
        if use_bm25 and candidate_items:
            bm25_results = self.bm25.score(
                query=query,
                evidence_items=candidate_items,
                top_k=len(candidate_items),
            )

        bm25_map: Dict[str, float] = {it.evidence_id: score for it, score in bm25_results}
        dense_map: Dict[str, float] = {it.evidence_id: max(0.0, score) for it, score in dense_results}
        visual_map: Dict[str, float] = {it.evidence_id: max(0.0, score) for it, score in visual_results}

        # 4. Reciprocal Rank Fusion across active channels
        ranked_lists = []
        weights = []
        if dense_results:
            ranked_lists.append(dense_results)
            weights.append(1.0)
        if visual_results:
            ranked_lists.append(visual_results)
            weights.append(0.85)
        if bm25_results:
            ranked_lists.append(bm25_results)
            weights.append(0.95)

        if ranked_lists:
            fused_candidates = reciprocal_rank_fusion(
                ranked_lists=ranked_lists,
                k=self.rrf_k,
                weights=weights,
                top_k=max(pool_k, top_k),
            )
        else:
            fused_candidates = dense_results[:pool_k]

        # 5. Calibrate pre-rerank hybrid scores in [0, 1]
        pre_rerank: List[Tuple[CanonicalEvidence, float]] = []
        max_possible_rrf = sum(w / (self.rrf_k + 1) for w in weights) if weights else 1.0
        for it, rrf_score in fused_candidates:
            d_sim = dense_map.get(it.evidence_id, 0.0)
            v_sim = visual_map.get(it.evidence_id, 0.0)
            b_sim = bm25_map.get(it.evidence_id, 0.0)
            norm_rrf = min(1.0, rrf_score / max(max_possible_rrf, 1e-6))

            sem_score = max(d_sim, v_sim)
            if use_bm25:
                hybrid_score = round(min(1.0, 0.45 * sem_score + 0.30 * b_sim + 0.25 * norm_rrf), 4)
            else:
                hybrid_score = round(min(1.0, 0.65 * sem_score + 0.35 * norm_rrf), 4)

            it_copy = it.model_copy(deep=True)
            it_copy.metadata["dense_similarity"] = round(d_sim, 4)
            it_copy.metadata["visual_similarity"] = round(v_sim, 4)
            it_copy.metadata["bm25_score"] = round(b_sim, 4)
            it_copy.metadata["rrf_score"] = round(rrf_score, 6)
            it_copy.metadata["best_similarity_score"] = round(max(d_sim, v_sim, b_sim), 4)
            pre_rerank.append((it_copy, hybrid_score))

        pre_rerank.sort(key=lambda x: x[1], reverse=True)

        # 6. Cross-Encoder Reranking (when enabled)
        should_rerank = self.reranker is not None and (
            self.reranker.enabled if use_reranker is None else use_reranker
        )
        if should_rerank and pre_rerank:
            rerank_pool = pre_rerank[: max(self.reranker_candidate_pool, top_k * 3)]
            return self.reranker.rerank(query=query, candidates=rerank_pool, top_k=top_k)

        return pre_rerank[:top_k]
