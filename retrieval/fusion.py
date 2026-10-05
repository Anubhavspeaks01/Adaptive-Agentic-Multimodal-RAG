"""Reciprocal Rank Fusion (RRF) for Multimodal Hybrid Retrieval.

Implements the formal RRF algorithm:
    RRF(d) = sum_{m in M} [ w_m / (k + rank_m(d)) ]
with default smoothing constant k = 60.
"""

from typing import Dict, List, Optional, Tuple
from ingestion.schemas import CanonicalEvidence


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[CanonicalEvidence, float]]],
    k: int = 60,
    weights: Optional[List[float]] = None,
    top_k: Optional[int] = None,
) -> List[Tuple[CanonicalEvidence, float]]:
    """Combines multiple ranked lists of evidence items into a single unified ranking using RRF.
    
    Args:
        ranked_lists: A list of ranked evidence lists, each containing (CanonicalEvidence, score) tuples.
        k: Smoothing constant (default 60 as defined in the research paper).
        weights: Optional channel weights for each modality ranking list (defaults to uniform 1.0).
        top_k: Maximum number of fused results to return.
        
    Returns:
        Fused list of (CanonicalEvidence, rrf_score) tuples sorted descending by RRF score.
    """
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)
    elif len(weights) != len(ranked_lists):
        raise ValueError(
            f"Length of weights ({len(weights)}) must match number of ranked lists ({len(ranked_lists)})."
        )

    rrf_scores: Dict[str, float] = {}
    evidence_map: Dict[str, CanonicalEvidence] = {}
    best_sim_scores: Dict[str, float] = {}

    for list_idx, rank_list in enumerate(ranked_lists):
        w = weights[list_idx]
        for rank, (item, sim_score) in enumerate(rank_list, start=1):
            eid = item.evidence_id
            if eid not in evidence_map:
                evidence_map[eid] = item
                rrf_scores[eid] = 0.0
                best_sim_scores[eid] = sim_score
            else:
                best_sim_scores[eid] = max(best_sim_scores[eid], sim_score)

            # Reciprocal rank increment: w_m / (k + rank)
            rrf_scores[eid] += w / (k + rank)

    # Sort items by RRF score descending
    sorted_eids = sorted(rrf_scores.keys(), key=lambda eid: rrf_scores[eid], reverse=True)

    if top_k is not None:
        sorted_eids = sorted_eids[:top_k]

    results: List[Tuple[CanonicalEvidence, float]] = []
    for eid in sorted_eids:
        item = evidence_map[eid]
        # Attach fusion metadata
        item_copy = item.model_copy(deep=True)
        item_copy.metadata["rrf_score"] = float(rrf_scores[eid])
        item_copy.metadata["best_similarity_score"] = float(best_sim_scores[eid])
        results.append((item_copy, float(rrf_scores[eid])))

    return results
