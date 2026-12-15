"""Multimodal Indexer Pipeline.

Processes ExtractedDocument canonical evidence items, computes dense text embeddings (BGE-M3)
for text/tables/captions/figure-descriptions AND dedicated SigLIP visual embeddings in a
separate visual vector store (when configured) for true cross-modal text-to-image search.
"""

import logging
from typing import Dict, List, Optional
from ingestion.schemas import CanonicalEvidence, ExtractedDocument, ModalityType
from retrieval.base import EmbeddingModel, MultimodalEmbeddingModel, VectorStore
from retrieval.embeddings.multimodal_embeddings import DualMultimodalEmbedder, FastVisualEmbeddingModel
from retrieval.embeddings.text_embeddings import get_text_embedding_model

logger = logging.getLogger(__name__)


class MultimodalIndexer:
    """Indexes canonical multimodal evidence into semantic text and visual vector stores."""

    def __init__(
        self,
        vector_store: VectorStore,
        text_embedding_model: Optional[EmbeddingModel] = None,
        visual_embedding_model: Optional[MultimodalEmbeddingModel] = None,
        visual_store: Optional[VectorStore] = None,
    ):
        self.vector_store = vector_store
        self.visual_store = visual_store
        self.text_embedding = text_embedding_model or get_text_embedding_model()
        text_dim = getattr(self.vector_store, "dimension", 1024)
        self.visual_embedding = visual_embedding_model or FastVisualEmbeddingModel(dimension=text_dim)
        self.dual_embedder = DualMultimodalEmbedder(
            visual_model=self.visual_embedding,
            text_model=self.text_embedding,
        )

    def index_evidence_items(
        self, items: List[CanonicalEvidence]
    ) -> Dict[str, int]:
        """Index CanonicalEvidence items across semantic text and visual vector spaces."""
        if not items:
            return {"total": 0, "text": 0, "table": 0, "image": 0, "caption": 0, "visual_vectors": 0}

        text_items: List[CanonicalEvidence] = []
        table_items: List[CanonicalEvidence] = []
        image_items: List[CanonicalEvidence] = []
        caption_items: List[CanonicalEvidence] = []

        for item in items:
            mod = item.modality if isinstance(item.modality, ModalityType) else ModalityType(item.modality)
            if mod == ModalityType.TEXT:
                text_items.append(item)
            elif mod == ModalityType.TABLE:
                table_items.append(item)
            elif mod == ModalityType.IMAGE:
                image_items.append(item)
            elif mod == ModalityType.CAPTION:
                caption_items.append(item)

        total_indexed = 0
        visual_indexed = 0

        # 1. Index Text items
        if text_items:
            texts = [
                f"{item.section or ''}\n{item.content}".strip()
                for item in text_items
            ]
            embeddings = self.text_embedding.embed_documents(texts)
            self.vector_store.add_evidence(text_items, embeddings)
            total_indexed += len(text_items)

        # 2. Index Table items (Table Caption + Markdown)
        if table_items:
            tbl_texts = [
                f"Table Caption: {item.caption or ''}\n{item.content}".strip()
                for item in table_items
            ]
            embeddings = self.text_embedding.embed_documents(tbl_texts)
            self.vector_store.add_evidence(table_items, embeddings)
            total_indexed += len(table_items)

        # 3. Index Caption items
        if caption_items:
            cap_texts = [item.content for item in caption_items]
            embeddings = self.text_embedding.embed_documents(cap_texts)
            self.vector_store.add_evidence(caption_items, embeddings)
            total_indexed += len(caption_items)

        # 4. Index Image items into BOTH semantic text store (VLM description + caption)
        #    and dedicated visual store (SigLIP image features)
        if image_items:
            semantic_texts = []
            for item in image_items:
                parts = []
                if item.caption:
                    parts.append(item.caption)
                if item.content and item.content != item.caption:
                    parts.append(item.content)
                semantic_texts.append(" ".join(parts).strip() or f"Figure on page {item.page}")

            semantic_embeddings = self.text_embedding.embed_documents(semantic_texts)
            self.vector_store.add_evidence(image_items, semantic_embeddings)
            total_indexed += len(image_items)

            if self.visual_store is not None:
                image_paths = [item.source_path or "" for item in image_items]
                visual_vecs = self.visual_embedding.embed_images(image_paths)
                if visual_vecs and len(visual_vecs) == len(image_items):
                    self.visual_store.add_evidence(image_items, visual_vecs)
                    visual_indexed = len(image_items)

        return {
            "total": total_indexed,
            "text": len(text_items),
            "table": len(table_items),
            "image": len(image_items),
            "caption": len(caption_items),
            "visual_vectors": visual_indexed,
        }

    def index_document(self, doc: ExtractedDocument) -> Dict[str, int]:
        """Index all canonical evidence items in an ExtractedDocument."""
        return self.index_evidence_items(doc.evidence_items)
