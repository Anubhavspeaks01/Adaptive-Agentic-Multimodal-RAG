"""Tests for FAISS and Qdrant Vector Stores."""

from pathlib import Path
import pytest
from ingestion.schemas import BoundingBox, CanonicalEvidence, ModalityType
from retrieval.vector_stores.faiss_store import FaissVectorStore
from retrieval.vector_stores.qdrant_store import QdrantVectorStore


def create_sample_evidence(doc_id: str = "doc_test") -> list[CanonicalEvidence]:
    return [
        CanonicalEvidence(
            evidence_id=f"{doc_id}_p1_txt_001",
            document_id=doc_id,
            modality=ModalityType.TEXT,
            page=1,
            section="Executive Summary",
            content="In FY2024, our total revenue reached $64 million with strong growth.",
            bounding_box=BoundingBox(x0=50.0, y0=100.0, x1=500.0, y1=140.0),
        ),
        CanonicalEvidence(
            evidence_id=f"{doc_id}_p2_tbl_001",
            document_id=doc_id,
            modality=ModalityType.TABLE,
            page=2,
            section="Financials",
            content="| Quarter | Revenue | Growth |\n| Q4 | $64M | 14% |",
            caption="Table 1: Financial Overview",
            bounding_box=BoundingBox(x0=50.0, y0=200.0, x1=500.0, y1=350.0),
        ),
        CanonicalEvidence(
            evidence_id=f"{doc_id}_p3_img_001",
            document_id=doc_id,
            modality=ModalityType.IMAGE,
            page=3,
            section="Projections",
            content="Figure 3 line chart showing $41M constant currency",
            caption="Figure 3: FY2023 Constant Currency vs FY2024",
            source_path="/tmp/figure3.png",
            bounding_box=BoundingBox(x0=100.0, y0=100.0, x1=400.0, y1=400.0),
        ),
    ]


def test_faiss_vector_store_add_and_search():
    store = FaissVectorStore(dimension=4, index_name="test_faiss")
    items = create_sample_evidence()

    # Pre-calculated orthogonal vectors
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]

    store.add_evidence(items, embeddings)
    assert store.count() == 3

    # Search for first item
    query_vec = [0.9, 0.1, 0.0, 0.0]
    hits = store.search(query_vec, top_k=2)
    assert len(hits) == 2
    assert hits[0][0].evidence_id == "doc_test_p1_txt_001"
    assert hits[0][1] > 0.9


def test_faiss_vector_store_modality_filter():
    store = FaissVectorStore(dimension=4, index_name="test_filter")
    items = create_sample_evidence()
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    store.add_evidence(items, embeddings)

    # Filter strictly for tables
    hits = store.search(
        query_embedding=[1.0, 1.0, 0.0, 0.0],
        top_k=5,
        modality=ModalityType.TABLE,
    )
    assert len(hits) == 1
    assert hits[0][0].modality == ModalityType.TABLE
    assert hits[0][0].evidence_id == "doc_test_p2_tbl_001"


def test_faiss_vector_store_persistence(tmp_path: Path):
    store = FaissVectorStore(dimension=4, index_name="persist_index")
    items = create_sample_evidence()
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    store.add_evidence(items, embeddings)
    store.save(str(tmp_path))

    # Reload into new instance
    new_store = FaissVectorStore(dimension=4, index_name="persist_index")
    new_store.load(str(tmp_path))

    assert new_store.count() == 3
    hits = new_store.search([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0][0].evidence_id == "doc_test_p1_txt_001"


def test_qdrant_vector_store_in_memory():
    store = QdrantVectorStore(
        collection_name="test_mem_collection",
        dimension=4,
        location=":memory:",
    )
    items = create_sample_evidence()
    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    store.add_evidence(items, embeddings)
    assert store.count() == 3

    hits = store.search(
        query_embedding=[0.0, 1.0, 0.0, 0.0],
        top_k=2,
        modality=ModalityType.TABLE,
    )
    assert len(hits) >= 1
    assert hits[0][0].modality == ModalityType.TABLE


def test_faiss_vector_store_delete_document_and_clear():
    store = FaissVectorStore(dimension=4, index_name="test_del")
    items_doc1 = create_sample_evidence("doc_1")
    items_doc2 = create_sample_evidence("doc_2")

    embeddings = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]

    store.add_evidence(items_doc1, embeddings)
    store.add_evidence(items_doc2, embeddings)
    assert store.count() == 6

    # Delete doc_1
    store.delete_document("doc_1")
    assert store.count() == 3
    assert all(item.document_id == "doc_2" for item in store.items)

    # Search should now only find doc_2 items (3 items)
    hits = store.search([1.0, 0.0, 0.0, 0.0], top_k=5)
    assert len(hits) == 3
    assert all(hit[0].document_id == "doc_2" for hit in hits)

    # Clear should remove everything
    store.clear()
    assert store.count() == 0
    assert len(store.search([1.0, 0.0, 0.0, 0.0])) == 0
