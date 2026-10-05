"""Multimodal Indexer Pipeline.

Processes ExtractedDocument canonical evidence items, computes dense text embeddings
and visual/caption dual representations, and indexes them into vector storage.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional
from ingestion.schemas import CanonicalEvidence, ExtractedDocument, ModalityType
from retrieval.base import EmbeddingModel, MultimodalEmbeddingModel, VectorStore
from retrieval.embeddings.multimodal_embeddings import DualMultimodalEmbedder, FastVisualEmbeddingModel
from retrieval.embeddings.text_embeddings import get_text_embedding_model

logger = logging.getLogger(__name__)


class MultimodalIndexer:
    """Indexes canonical multimodal evidence into vector stores."""

    def __init__(
        self,
        vector_store: VectorStore,
        text_embedding_model: Optional[EmbeddingModel] = None,
        visual_embedding_model: Optional[MultimodalEmbeddingModel] = None,
    ):
        self.vector_store = vector_store
        self.text_embedding = text_embedding_model or get_text_embedding_model()
        self.visual_embedding = visual_embedding_model or FastVisualEmbeddingModel(
            dimension=self.vector_store.dimension if hasattr(self.vector_store, "dimension") else 1024
        )
        self.dual_embedder = DualMultimodalEmbedder(
            visual_model=self.visual_embedding,
            text_model=self.text_embedding,
        )

    def index_evidence_items(
        self, items: List[CanonicalEvidence]
    ) -> Dict[str, int]:
        """Indexes a list of CanonicalEvidence items into the vector store.
        
        Handles Text, Table, Image, and Caption modalities with proper embedding strategies.
        """
        if not items:
            return {"total": 0, "text": 0, "table": 0, "image": 0, "caption": 0}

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

        # 1. Index Text items
        if text_items:
            texts = [
                f"{item.section or ''}\n{item.content}".strip()
                for item in text_items
            ]
            embeddings = self.text_embedding.embed_documents(texts)
            self.vector_store.add_evidence(text_items, embeddings)
            total_indexed += len(text_items)

        # 2. Index Table items (Table Markdown + Caption)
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

        # 4. Index Image items (Dual representation: Visual layout + Caption fallback)
        if image_items:
            img_embeddings: List[List[float]] = []
            for item in image_items:
                dual_result = self.dual_embedder.embed_figure(
                    image_path=item.source_path,
                    caption=item.caption,
                    description=item.content,
                )
                # If visual embedding exists, use it; otherwise fallback to caption embedding
                vec = dual_result.get("visual") or dual_result.get("caption")
                if vec is None:
                    vec = self.text_embedding.embed_query(item.content)
                img_embeddings.append(vec)

            self.vector_store.add_evidence(image_items, img_embeddings)
            total_indexed += len(image_items)

        return {
            "total": total_indexed,
            "text": len(text_items),
            "table": len(table_items),
            "image": len(image_items),
            "caption": len(caption_items),
        }

    def index_document(self, doc: ExtractedDocument) -> Dict[str, int]:
        """Indexes all canonical evidence items in an ExtractedDocument."""
        return self.index_evidence_items(doc.evidence_items)
