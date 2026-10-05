"""Retrieval and vector indexing service for API and UI layers."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from config.settings import get_settings
from ingestion.schemas import CanonicalEvidence, ExtractedDocument, ModalityType
from retrieval.embeddings import get_text_embedding_model
from retrieval.hybrid_retriever import HybridMultimodalRetriever
from retrieval.indexer import MultimodalIndexer
from retrieval.vector_stores import FaissVectorStore, QdrantVectorStore

logger = logging.getLogger(__name__)

_retrieval_service_instance: Optional["RetrievalService"] = None


class RetrievalService:
    """Service managing vector indexing, storage persistence, and hybrid multimodal search."""

    def __init__(self):
        self.settings = get_settings()
        self._init_components()

    def _init_components(self) -> None:
        dim = self.settings.retrieval.embedding.dimension
        store_type = self.settings.retrieval.vector_store.type.lower()
        store_path = self.settings.retrieval.vector_store.path

        # 1. Initialize Vector Store
        if store_type == "qdrant":
            self.vector_store = QdrantVectorStore(
                collection_name="multimodal_evidence",
                dimension=dim,
                location=store_path or ":memory:",
                url=getattr(self.settings.retrieval.vector_store, "host", None),
            )
        else:
            self.vector_store = FaissVectorStore(dimension=dim, index_name="multimodal_index")
            # Try to load existing persisted index if available
            try:
                if Path(store_path).is_dir():
                    self.vector_store.load(store_path)
            except Exception as e:
                logger.info(f"No existing FAISS index loaded from {store_path}: {e}")

        # 2. Initialize Text Embedding Model
        self.text_embedder = get_text_embedding_model(
            provider=self.settings.retrieval.embedding.provider,
            model_name=self.settings.retrieval.embedding.model_name,
            dimension=dim,
        )

        # 3. Initialize Indexer and Retriever
        self.indexer = MultimodalIndexer(
            vector_store=self.vector_store,
            text_embedding_model=self.text_embedder,
        )

        self.retriever = HybridMultimodalRetriever(
            vector_store=self.vector_store,
            text_embedding_model=self.text_embedder,
            rrf_k=self.settings.retrieval.rrf_k,
        )

    def persist(self) -> None:
        """Persist vector index to disk."""
        store_path = self.settings.retrieval.vector_store.path
        try:
            self.vector_store.save(store_path)
        except Exception as e:
            logger.warning(f"Error persisting vector store to {store_path}: {e}")

    def index_document(self, doc: ExtractedDocument) -> Dict[str, int]:
        """Index all canonical evidence units from an ExtractedDocument with deduplication."""
        doc_id = doc.metadata.document_id
        if hasattr(self.vector_store, "delete_document"):
            self.vector_store.delete_document(doc_id)

        counts = self.indexer.index_document(doc)
        self.persist()
        return counts

    def delete_document(self, document_id: str) -> bool:
        """Remove document vectors from vector store and persist."""
        if hasattr(self.vector_store, "delete_document"):
            self.vector_store.delete_document(document_id)
            self.persist()
            return True
        return False

    def index_document_by_id(self, document_id: str) -> Optional[Dict[str, int]]:
        """Load document from extracted storage and index its evidence."""
        extracted_path = Path(self.settings.paths.extracted) / f"{document_id}.json"
        if not extracted_path.is_file():
            return None
        with open(extracted_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        doc = ExtractedDocument.model_validate(data)
        return self.index_document(doc)

    def index_all_existing_documents(self) -> Dict[str, Any]:
        """Scan data/extracted, clear existing index, and re-index all previously ingested documents cleanly."""
        self.vector_store.clear()
        extracted_dir = Path(self.settings.paths.extracted)
        results = {}
        if not extracted_dir.is_dir():
            self.persist()
            return results

        for json_file in extracted_dir.glob("*.json"):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                doc = ExtractedDocument.model_validate(data)
                counts = self.indexer.index_document(doc)
                results[doc.metadata.document_id] = counts
            except Exception as e:
                logger.warning(f"Failed to auto-index {json_file.name}: {e}")

        self.persist()
        return results

    def retrieve(
        self,
        query: str,
        document_id: Optional[str] = None,
        modalities: Optional[List[str]] = None,
        target_pages: Optional[List[int]] = None,
        top_k: int = 5,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Execute hybrid search using the retriever."""
        # Convert string modalities to ModalityType enums
        parsed_mods = None
        if modalities:
            parsed_mods = [ModalityType(m) for m in modalities if m in [e.value for e in ModalityType]]

        return self.retriever.retrieve(
            query=query,
            top_k=top_k,
            modalities=parsed_mods,
            document_id=document_id,
            target_pages=target_pages,
        )

    def get_status(self) -> Dict[str, Any]:
        """Return index statistics and active model configurations."""
        return {
            "vector_store_type": self.settings.retrieval.vector_store.type,
            "total_vectors": self.vector_store.count(),
            "embedding_model": self.settings.retrieval.embedding.model_name,
            "dimension": self.vector_store.dimension if hasattr(self.vector_store, "dimension") else 1024,
            "rrf_k": self.settings.retrieval.rrf_k,
        }


def get_retrieval_service() -> RetrievalService:
    """Singleton getter for RetrievalService."""
    global _retrieval_service_instance
    if _retrieval_service_instance is None:
        _retrieval_service_instance = RetrievalService()
    return _retrieval_service_instance
