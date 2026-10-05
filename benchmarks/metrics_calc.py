"""Metrics Calculation Suite for Multimodal RAG Evaluation (Milestone 8).

Implements standard IR and factual grounding metrics:
- Recall@K and MRR
- Claim Support Rate and Contradiction Rate
- Abstention Precision, Recall, and F1-Score
- Verification Confidence Score (VCS) Calibration
"""

import math
from typing import Any, Dict, List


def calculate_retrieval_metrics(
    retrieved_ids_list: List[List[str]],
    gold_relevant_ids_list: List[List[str]],
    k: int = 5,
) -> Dict[str, float]:
    """Compute Recall@K and Mean Reciprocal Rank (MRR)."""
    recalls = []
    reciprocal_ranks = []

    for retrieved, gold in zip(retrieved_ids_list, gold_relevant_ids_list):
        if not gold:
            continue
        gold_set = set(gold)
        top_k = retrieved[:k]
        hits = sum(1 for item in top_k if item in gold_set)
        recalls.append(hits / len(gold_set))

        # MRR
        rr = 0.0
        for rank, item in enumerate(retrieved, start=1):
            if item in gold_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return {
        f"recall@{k}": round(sum(recalls) / len(recalls) if recalls else 0.0, 4),
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0, 4),
    }


def calculate_grounding_metrics(
    eval_results: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute Claim Support Rate, Contradiction Rate, and Abstention Metrics."""
    total_claims = 0
    supported_claims = 0
    contradicted_claims = 0

    tp_abstain = 0  # Abstention true positive (should abstain and did abstain)
    fp_abstain = 0  # Abstention false positive (should not abstain but did)
    fn_abstain = 0  # Abstention false negative (should abstain but answered)
    tn_abstain = 0  # Abstention true negative (should not abstain and answered)

    for item in eval_results:
        claims = item.get("claims", [])
        total_claims += len(claims)
        for c in claims:
            status = c.get("status") if isinstance(c, dict) else getattr(c, "status", None)
            status_val = status.value if hasattr(status, "value") else str(status)
            if status_val == "SUPPORTED":
                supported_claims += 1
            elif status_val == "CONTRADICTED":
                contradicted_claims += 1

        abstained = item.get("abstained", False)
        expected_abstained = item.get("expected_abstained", False)

        if expected_abstained and abstained:
            tp_abstain += 1
        elif not expected_abstained and abstained:
            fp_abstain += 1
        elif expected_abstained and not abstained:
            fn_abstain += 1
        else:
            tn_abstain += 1

    claim_support_rate = (supported_claims / total_claims) if total_claims > 0 else 1.0
    contradiction_rate = (contradicted_claims / total_claims) if total_claims > 0 else 0.0

    abstention_precision = (tp_abstain / (tp_abstain + fp_abstain)) if (tp_abstain + fp_abstain) > 0 else 1.0
    abstention_recall = (tp_abstain / (tp_abstain + fn_abstain)) if (tp_abstain + fn_abstain) > 0 else 1.0
    abstention_f1 = (
        (2 * abstention_precision * abstention_recall) / (abstention_precision + abstention_recall)
        if (abstention_precision + abstention_recall) > 0
        else 1.0
    )

    return {
        "claim_support_rate": round(claim_support_rate, 4),
        "contradiction_rate": round(contradiction_rate, 4),
        "abstention_precision": round(abstention_precision, 4),
        "abstention_recall": round(abstention_recall, 4),
        "abstention_f1": round(abstention_f1, 4),
        "total_claims_evaluated": total_claims,
    }
