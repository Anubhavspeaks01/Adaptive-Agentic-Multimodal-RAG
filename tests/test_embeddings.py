"""Tests for text and multimodal embedding models."""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from retrieval.embeddings.text_embeddings import (
    BGEM3EmbeddingModel,
    FastTextEmbeddingModel,
    get_text_embedding_model,
)
from retrieval.embeddings.multimodal_embeddings import (
    DualMultimodalEmbedder,
    FastVisualEmbeddingModel,
    SigLIPEmbeddingModel,
)


def test_fast_text_embedding_dimension_and_normalization():
    model = FastTextEmbeddingModel(dimension=1024)
    vec = model.embed_query("Annual revenue of $64M in FY2024")
    assert len(vec) == 1024
    norm = np.linalg.norm(np.array(vec))
    assert pytest.approx(norm, rel=1e-3) == 1.0


def test_fast_text_semantic_similarity():
    model = FastTextEmbeddingModel(dimension=1024)
    v1 = np.array(model.embed_query("Total Q4 revenue was 64 million dollars"))
    v2 = np.array(model.embed_query("Q4 revenue reached 64 million"))
    v3 = np.array(model.embed_query("Clinical trial cancer patient biology protein structure"))

    sim_similar = np.dot(v1, v2)
    sim_dissimilar = np.dot(v1, v3)
    assert sim_similar > sim_dissimilar


def test_bge_m3_fallback_and_api():
    model = BGEM3EmbeddingModel(model_name="BAAI/bge-m3", dimension=1024)
    assert model.dimension == 1024

    texts = ["First test sentence", "Second test financial table"]
    embeddings = model.embed_documents(texts)
    assert len(embeddings) == 2
    assert len(embeddings[0]) == 1024
    assert len(embeddings[1]) == 1024


def test_fast_visual_embedding(tmp_path: Path):
    # Create synthetic test image
    img_path = tmp_path / "test_chart.png"
    img = Image.new("RGB", (300, 200), color=(100, 150, 200))
    img.save(img_path)

    model = FastVisualEmbeddingModel(dimension=1024)
    vecs = model.embed_images([str(img_path)])
    assert len(vecs) == 1
    assert len(vecs[0]) == 1024
    norm = np.linalg.norm(np.array(vecs[0]))
    assert pytest.approx(norm, rel=1e-3) == 1.0


def test_dual_multimodal_embedder(tmp_path: Path):
    img_path = tmp_path / "figure3.png"
    img = Image.new("RGB", (250, 250), color=(200, 50, 50))
    img.save(img_path)

    dual = DualMultimodalEmbedder()
    res = dual.embed_figure(
        image_path=str(img_path),
        caption="Figure 3: FY2024 Revenue Breakdown",
        description="Bar chart showing quarterly performance",
    )

    assert "visual" in res
    assert "caption" in res
    assert len(res["visual"]) == 1024
    assert len(res["caption"]) == 1024
