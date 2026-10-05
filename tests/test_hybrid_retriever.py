"""Tests for MultimodalIndexer and HybridMultimodalRetriever."""

from pathlib import Path
import pytest
from PIL import Image

from ingestion.schemas import (
    BoundingBox,
    CanonicalEvidence,
    DocumentMetadata,
    ExtractedDocument,
    ExtractedFigure,
    ExtractedTable,
    ExtractedTextBlock,
    ModalityType,
)
from retrieval.embeddings.text_embeddings import FastTextEmbeddingModel
from retrieval.hybrid_retriever import HybridMultimodalRetriever
from retrieval.indexer import MultimodalIndexer
from retrieval.vector_stores.faiss_store import FaissVectorStore


@pytest.fixture
def sample_document(tmp_path: Path) -> ExtractedDocument:
    # Create sample figure
    img_path = tmp_path / "chart_fig1.png"
    img = Image.new("RGB", (200, 200), color="blue")
    img.save(img_path)

    doc_meta = DocumentMetadata(
        document_id="doc_m2_sample",
        filename="sample_report.pdf",
        num_pages=3,
    )

    text_ev = CanonicalEvidence(
        evidence_id="doc_m2_sample_p1_txt_001",
        document_id="doc_m2_sample",
        modality=ModalityType.TEXT,
        page=1,
        section="Executive Summary",
        content="The FY2024 total consolidated revenue reached $64 million, representing a 14% growth.",
        bounding_box=BoundingBox(x0=50.0, y0=50.0, x1=400.0, y1=80.0),
    )

    table_ev = CanonicalEvidence(
        evidence_id="doc_m2_sample_p2_tbl_001",
        document_id="doc_m2_sample",
        modality=ModalityType.TABLE,
        page=2,
        section="Financial Highlights",
        content="| Segment | Revenue |\n| North America | $40M |\n| EMEA | $24M |",
        caption="Table 1: Revenue by Region",
        bounding_box=BoundingBox(x0=50.0, y0=150.0, x1=500.0, y1=300.0),
    )

    image_ev = CanonicalEvidence(
        evidence_id="doc_m2_sample_p3_img_001",
        document_id="doc_m2_sample",
        modality=ModalityType.IMAGE,
        page=3,
        section="Projections",
        content="Figure 2 bar chart illustrating regional breakdown of FY2024 revenue",
        caption="Figure 2: Regional Segment Growth Chart",
        source_path=str(img_path),
        bounding_box=BoundingBox(x0=100.0, y0=100.0, x1=450.0, y1=450.0),
    )

    return ExtractedDocument(
        metadata=doc_meta,
        text_blocks=[
            ExtractedTextBlock(
                block_id="blk_0",
                page=1,
                text=text_ev.content,
                bounding_box=text_ev.bounding_box,
            )
        ],
        tables=[
            ExtractedTable(
                table_id="tbl_0",
                page=2,
                bounding_box=table_ev.bounding_box,
                markdown=table_ev.content,
                caption=table_ev.caption,
            )
        ],
        figures=[
            ExtractedFigure(
                figure_id="fig_0",
                page=3,
                bounding_box=image_ev.bounding_box,
                image_path=str(img_path),
                caption=image_ev.caption,
            )
        ],
        evidence_items=[text_ev, table_ev, image_ev],
    )


def test_indexer_and_hybrid_retrieval(sample_document: ExtractedDocument):
    store = FaissVectorStore(dimension=1024, index_name="sample_test")
    embedder = FastTextEmbeddingModel(dimension=1024)

    indexer = MultimodalIndexer(
        vector_store=store,
        text_embedding_model=embedder,
    )

    stats = indexer.index_document(sample_document)
    assert stats["total"] == 3
    assert stats["text"] == 1
    assert stats["table"] == 1
    assert stats["image"] == 1

    retriever = HybridMultimodalRetriever(
        vector_store=store,
        text_embedding_model=embedder,
        rrf_k=60,
    )

    # Hybrid search
    results = retriever.retrieve(
        query="What is the revenue for North America in the table?",
        top_k=3,
    )

    assert len(results) > 0
    top_item, rrf_score = results[0]
    assert rrf_score > 0.0
    assert "rrf_score" in top_item.metadata


def test_hybrid_retriever_modality_routing(sample_document: ExtractedDocument):
    store = FaissVectorStore(dimension=1024, index_name="routing_test")
    embedder = FastTextEmbeddingModel(dimension=1024)

    indexer = MultimodalIndexer(vector_store=store, text_embedding_model=embedder)
    indexer.index_document(sample_document)

    retriever = HybridMultimodalRetriever(vector_store=store, text_embedding_model=embedder)

    # Specifically request only tables
    tbl_results = retriever.retrieve(
        query="regional breakdown",
        modalities=[ModalityType.TABLE],
        top_k=2,
    )
    assert len(tbl_results) == 1
    assert tbl_results[0][0].modality == ModalityType.TABLE
