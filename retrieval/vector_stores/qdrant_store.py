"""Qdrant Vector Store implementation for scalable multimodal evidence retrieval.

Supports in-memory mode, local disk storage, and remote Qdrant cluster connections.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union
from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.base import VectorStore

logger = logging.getLogger(__name__)


class QdrantVectorStore(VectorStore):
    """Qdrant Vector Store integration with full payload filtering."""

    def __init__(
        self,
        collection_name: str = "multimodal_evidence",
        dimension: int = 1024,
        location: str = ":memory:",
        url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.collection_name = collection_name
        self.dimension = dimension
        self.location = location
        self.url = url
        self.api_key = api_key
        self._client = None
        self._count = 0
        self._fallback_items: List[CanonicalEvidence] = []
        self._init_client()

    def _init_client(self) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models

            if self.url:
                self._client = QdrantClient(url=self.url, api_key=self.api_key)
            elif self.location == ":memory:":
                self._client = QdrantClient(location=":memory:")
            else:
                self._client = QdrantClient(path=self.location)

            # Ensure collection exists
            collections = self._client.get_collections().collections
            names = [c.name for c in collections]
            if self.collection_name not in names:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.dimension,
                        distance=models.Distance.COSINE,
                    ),
                )
        except Exception as e:
            logger.warning(f"Could not initialize QdrantClient: {e}. Fallback mode active.")
            self._client = None

    def count(self) -> int:
        if self._client is not None:
            try:
                info = self._client.get_collection(self.collection_name)
                return info.points_count or 0
            except Exception:
                pass
        return self._count

    def clear(self) -> None:
        if self._client is not None:
            try:
                self._client.delete_collection(self.collection_name)
                self._init_client()
            except Exception:
                pass
        self._fallback_items = []
        self._count = 0

    def delete_document(self, document_id: str) -> None:
        """Remove all points belonging to a specific document."""
        if self._client is not None:
            try:
                from qdrant_client.http import models
                self._client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.FilterSelector(
                        filter=models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="document_id",
                                    match=models.MatchValue(value=document_id),
                                )
                            ]
                        )
                    ),
                )
            except Exception as e:
                logger.warning(f"Error deleting points for {document_id} from Qdrant: {e}")
        self._fallback_items = [it for it in self._fallback_items if it.document_id != document_id]
        self._count = len(self._fallback_items)

    def add_evidence(
        self,
        items: List[CanonicalEvidence],
        embeddings: Optional[List[List[float]]] = None,
    ) -> None:
        if not items:
            return

        if embeddings is None or len(embeddings) != len(items):
            raise ValueError("Embeddings matching the length of items must be provided.")

        if self._client is not None:
            try:
                from qdrant_client.http import models
                points = []
                for i, (item, emb) in enumerate(zip(items, embeddings)):
                    mod_str = item.modality.value if isinstance(item.modality, ModalityType) else str(item.modality)
                    payload = {
                        "evidence_id": item.evidence_id,
                        "document_id": item.document_id,
                        "modality": mod_str,
                        "page": item.page,
                        "section": item.section or "",
                        "content": item.content,
                        "caption": item.caption or "",
                        "figure_id": item.figure_id or "",
                        "table_id": item.table_id or "",
                        "source_path": item.source_path or "",
                        "bounding_box": item.bounding_box.model_dump() if item.bounding_box else None,
                        "metadata": item.metadata,
                    }
                    points.append(
                        models.PointStruct(
                            id=self._count + i + 1,
                            vector=emb,
                            payload=payload,
                        )
                    )
                self._client.upsert(collection_name=self.collection_name, points=points)
                self._count += len(points)
                return
            except Exception as e:
                logger.warning(f"Qdrant upsert failed: {e}")

        self._fallback_items.extend(items)
        self._count += len(items)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        modality: Optional[Union[ModalityType, str]] = None,
        document_id: Optional[str] = None,
        target_pages: Optional[List[int]] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        if self._client is not None:
            try:
                from qdrant_client.http import models
                must_conditions = []

                if modality is not None:
                    mod_str = modality.value if isinstance(modality, ModalityType) else str(modality)
                    must_conditions.append(
                        models.FieldCondition(key="modality", match=models.MatchValue(value=mod_str))
                    )

                if document_id is not None:
                    must_conditions.append(
                        models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
                    )

                if target_pages is not None and len(target_pages) > 0:
                    must_conditions.append(
                        models.FieldCondition(
                            key="page", match=models.MatchAny(any=target_pages)
                        )
                    )

                q_filter = models.Filter(must=must_conditions) if must_conditions else None

                # Query points
                hits = self._client.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    query_filter=q_filter,
                    limit=top_k,
                ).points

                results = []
                for hit in hits:
                    p = hit.payload
                    ev = CanonicalEvidence(
                        evidence_id=p["evidence_id"],
                        document_id=p["document_id"],
                        modality=ModalityType(p["modality"]),
                        page=p["page"],
                        section=p.get("section") or None,
                        content=p["content"],
                        caption=p.get("caption") or None,
                        figure_id=p.get("figure_id") or None,
                        table_id=p.get("table_id") or None,
                        source_path=p.get("source_path") or None,
                        bounding_box=p.get("bounding_box"),
                        metadata=p.get("metadata", {}),
                    )
                    results.append((ev, float(hit.score)))
                return results
            except Exception as e:
                logger.warning(f"Qdrant search failed: {e}")

        return []

    def get_items(self, document_id: Optional[str] = None) -> List[CanonicalEvidence]:
        """Return stored evidence items (for full-corpus BM25 scoring)."""
        if self._client is not None:
            try:
                from qdrant_client.http import models
                q_filter = None
                if document_id is not None:
                    q_filter = models.Filter(
                        must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
                    )
                points, _ = self._client.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=q_filter,
                    limit=10000,
                    with_payload=True,
                    with_vectors=False,
                )
                items = []
                for pt in points:
                    p = pt.payload or {}
                    items.append(
                        CanonicalEvidence(
                            evidence_id=p["evidence_id"],
                            document_id=p["document_id"],
                            modality=ModalityType(p["modality"]),
                            page=p["page"],
                            section=p.get("section") or None,
                            content=p["content"],
                            caption=p.get("caption") or None,
                            figure_id=p.get("figure_id") or None,
                            table_id=p.get("table_id") or None,
                            source_path=p.get("source_path") or None,
                            bounding_box=p.get("bounding_box"),
                            metadata=p.get("metadata", {}),
                        )
                    )
                return items
            except Exception as e:
                logger.warning(f"Qdrant scroll failed: {e}")

        if document_id is not None:
            return [it for it in self._fallback_items if it.document_id == document_id]
        return list(self._fallback_items)

    def save(self, path: str) -> None:
        """Qdrant automatically persists when path is configured during initialization."""
        pass

    def load(self, path: str) -> None:
        self.location = path
        self._init_client()
