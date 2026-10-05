"""Tests for Reciprocal Rank Fusion (RRF) mathematical algorithm."""

import pytest
from ingestion.schemas import CanonicalEvidence, ModalityType
from retrieval.fusion import reciprocal_rank_fusion


def make_evidence(eid: str, modality: ModalityType = ModalityType.TEXT) -> CanonicalEvidence:
    return CanonicalEvidence(
        evidence_id=eid,
        document_id="doc1",
        modality=modality,
        page=1,
        content=f"Content for {eid}",
    )


def test_rrf_mathematical_precision():
    # Item A: Rank 1 in List 1, Rank 2 in List 2
    # Item B: Rank 2 in List 1, Rank 1 in List 2
    # Item C: Rank 1 in List 1 only
    ev_a = make_evidence("item_a")
    ev_b = make_evidence("item_b")
    ev_c = make_evidence("item_c")

    list1 = [(ev_a, 0.95), (ev_b, 0.80)]
    list2 = [(ev_b, 0.90), (ev_a, 0.85)]

    fused = reciprocal_rank_fusion([list1, list2], k=60)
    assert len(fused) == 2

    # Score calculation: 1/(60+1) + 1/(60+2) = 1/61 + 1/62
    expected_score = (1.0 / 61.0) + (1.0 / 62.0)

    for item, score in fused:
        assert pytest.approx(score, rel=1e-5) == expected_score


def test_rrf_single_list_and_empty():
    ev_a = make_evidence("item_a")
    list1 = [(ev_a, 0.99)]

    fused = reciprocal_rank_fusion([list1], k=60)
    assert len(fused) == 1
    assert pytest.approx(fused[0][1], rel=1e-5) == (1.0 / 61.0)

    empty_fused = reciprocal_rank_fusion([])
    assert empty_fused == []


def test_rrf_top_k_truncation():
    list1 = [(make_evidence(f"item_{i}"), 1.0 - i * 0.1) for i in range(10)]
    fused = reciprocal_rank_fusion([list1], k=60, top_k=3)
    assert len(fused) == 3
    assert fused[0][0].evidence_id == "item_0"
