"""Metrics Calculation Suite for Multimodal RAG Evaluation (Milestone 8).

Implements standard IR, QA, LLM-as-a-Judge, and factual grounding metrics:
- Retrieval: Recall@K, MRR, Context Precision, Context Recall
- QA & Generation: Exact Match, ANLS (DocVQA/ChartQA), ROUGE-L, Semantic/BERTScore
- LLM-as-a-Judge: Faithfulness, Answer Relevance (with deterministic fallback)
- Agentic Grounding: Claim Support Rate, Contradiction Rate, Abstention Precision/Recall/F1
"""

import re
from typing import Any, Dict, List, Optional
from generation.llm_client import MultimodalLLMClient


def _normalize_answer(text: str) -> str:
    text = re.sub(r"\[[a-zA-Z0-9_\-]+\]", "", text or "")
    text = text.lower().strip()
    text = re.sub(r"[^\w\s.%$]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            ins = prev[j + 1] + 1
            dele = curr[j] + 1
            sub = prev[j] + (c1 != c2)
            curr.append(min(ins, dele, sub))
        prev = curr
    return prev[-1]


def compute_anls(prediction: str, gold_answers: List[str], threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (standard DocVQA/ChartQA metric)."""
    pred_n = _normalize_answer(prediction)
    if not pred_n or not gold_answers:
        return 0.0
    best = 0.0
    for g in gold_answers:
        g_n = _normalize_answer(g)
        if not g_n:
            continue
        if g_n in pred_n:
            best = max(best, 1.0)
            continue
        dist = _levenshtein(pred_n, g_n)
        nls = 1.0 - (dist / max(len(pred_n), len(g_n), 1))
        if nls >= threshold:
            best = max(best, nls)
    return round(best, 4)


def compute_exact_match(prediction: str, gold_answers: List[str]) -> float:
    pred_n = _normalize_answer(prediction)
    if not pred_n or not gold_answers:
        return 0.0
    for g in gold_answers:
        g_n = _normalize_answer(g)
        if g_n and (pred_n == g_n or g_n in pred_n):
            return 1.0
    return 0.0


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Compute ROUGE-L F1 using rouge-score if available, else LCS F1."""
    pred_clean = re.sub(r"\[[a-zA-Z0-9_\-]+\]", "", prediction or "").strip()
    ref_clean = (reference or "").strip()
    if not pred_clean or not ref_clean:
        return 0.0
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return round(float(scorer.score(ref_clean, pred_clean)["rougeL"].fmeasure), 4)
    except Exception:
        p_toks = _normalize_answer(pred_clean).split()
        r_toks = _normalize_answer(ref_clean).split()
        if not p_toks or not r_toks:
            return 0.0
        dp = [[0] * (len(r_toks) + 1) for _ in range(len(p_toks) + 1)]
        for i in range(1, len(p_toks) + 1):
            for j in range(1, len(r_toks) + 1):
                if p_toks[i - 1] == r_toks[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        lcs = dp[-1][-1]
        prec = lcs / len(p_toks)
        rec = lcs / len(r_toks)
        return round((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)


def compute_semantic_similarity_batch(
    predictions: List[str],
    references: List[str],
    embedder=None,
) -> List[float]:
    """Compute BERTScore F1 (if bert_score installed) or dense embedding cosine proxy."""
    if not predictions:
        return []
    clean_preds = [re.sub(r"\[[a-zA-Z0-9_\-]+\]", "", p or "").strip() or "empty" for p in predictions]
    clean_refs = [(r or "").strip() or "empty" for r in references]

    try:
        from bert_score import score as bert_score_fn
        _, _, f1 = bert_score_fn(clean_preds, clean_refs, lang="en", verbose=False)
        return [round(float(x), 4) for x in f1.tolist()]
    except Exception:
        pass

    if embedder is not None:
        try:
            import numpy as np
            p_vecs = np.array(embedder.embed_documents(clean_preds), dtype=np.float32)
            r_vecs = np.array(embedder.embed_documents(clean_refs), dtype=np.float32)
            sims = np.sum(p_vecs * r_vecs, axis=-1)
            return [round(max(0.0, min(1.0, float(s))), 4) for s in sims]
        except Exception:
            pass

    # Lexical Jaccard/F1 fallback
    scores = []
    for p, r in zip(clean_preds, clean_refs):
        pt = set(_normalize_answer(p).split())
        rt = set(_normalize_answer(r).split())
        if not pt or not rt:
            scores.append(0.0)
        else:
            inter = len(pt.intersection(rt))
            scores.append(round((2 * inter) / (len(pt) + len(rt)), 4))
    return scores


def judge_faithfulness_and_relevance(
    query: str,
    answer: str,
    contexts: List[str],
    llm_client: Optional[MultimodalLLMClient] = None,
) -> Dict[str, float]:
    """Evaluate Faithfulness and Answer Relevance via Gemini LLM-as-a-Judge (with fallback)."""
    if not answer.strip():
        return {"faithfulness": 0.0, "answer_relevance": 0.0}

    client = llm_client or MultimodalLLMClient()
    if client.is_available and contexts:
        ctx_str = "\n---\n".join(c[:900] for c in contexts[:6])
        prompt = (
            "Score the generated answer on two metrics between 0.0 and 1.0:\n"
            "1. faithfulness: fraction of claims in ANSWER strictly supported by CONTEXT.\n"
            "2. answer_relevance: how directly and completely ANSWER addresses QUERY.\n"
            'Return JSON: {"faithfulness": 0.0, "answer_relevance": 0.0}\n\n'
            f"QUERY: {query}\n\nCONTEXT:\n{ctx_str}\n\nANSWER:\n{answer}"
        )
        parsed, _ = client.generate_json(
            prompt=prompt,
            system_prompt="You are an impartial RAG evaluation judge. Output valid JSON only.",
            temperature=0.0,
        )
        if isinstance(parsed, dict):
            try:
                f = min(1.0, max(0.0, float(parsed.get("faithfulness", 0.0))))
                r = min(1.0, max(0.0, float(parsed.get("answer_relevance", 0.0))))
                return {"faithfulness": round(f, 4), "answer_relevance": round(r, 4)}
            except (TypeError, ValueError):
                pass

    # Deterministic lexical fallback
    ans_toks = set(_normalize_answer(answer).split())
    q_toks = {t for t in _normalize_answer(query).split() if len(t) > 2}
    ctx_toks = set(_normalize_answer(" ".join(contexts)).split())

    faith = len(ans_toks.intersection(ctx_toks)) / max(len(ans_toks), 1) if contexts else 0.0
    rel = len(ans_toks.intersection(q_toks)) / max(len(q_toks), 1) if q_toks else 0.5
    return {"faithfulness": round(min(1.0, faith), 4), "answer_relevance": round(min(1.0, rel), 4)}


def calculate_retrieval_metrics(
    retrieved_ids_list: List[List[str]],
    gold_relevant_ids_list: List[List[str]],
    k: int = 5,
) -> Dict[str, float]:
    """Compute Recall@K, MRR, Context Precision, and Context Recall."""
    recalls = []
    precisions = []
    reciprocal_ranks = []

    for retrieved, gold in zip(retrieved_ids_list, gold_relevant_ids_list):
        if not gold:
            continue
        gold_set = set(gold)
        top_k = retrieved[:k]
        hits = sum(1 for item in top_k if item in gold_set)
        recalls.append(hits / len(gold_set))
        precisions.append(hits / max(len(top_k), 1))

        rr = 0.0
        for rank, item in enumerate(retrieved, start=1):
            if item in gold_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return {
        f"recall@{k}": round(sum(recalls) / len(recalls) if recalls else 0.0, 4),
        "context_recall": round(sum(recalls) / len(recalls) if recalls else 0.0, 4),
        "context_precision": round(sum(precisions) / len(precisions) if precisions else 0.0, 4),
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0, 4),
    }


def calculate_grounding_metrics(
    eval_results: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute Claim Support Rate, Contradiction Rate, and Abstention Metrics."""
    total_claims = 0
    supported_claims = 0
    contradicted_claims = 0

    tp_abstain = 0
    fp_abstain = 0
    fn_abstain = 0
    tn_abstain = 0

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

    if (tp_abstain + fp_abstain + fn_abstain) == 0:
        abstention_precision = 1.0
        abstention_recall = 1.0
        abstention_f1 = 1.0
    else:
        abstention_precision = (tp_abstain / (tp_abstain + fp_abstain)) if (tp_abstain + fp_abstain) > 0 else 0.0
        abstention_recall = (tp_abstain / (tp_abstain + fn_abstain)) if (tp_abstain + fn_abstain) > 0 else 0.0
        abstention_f1 = (
            (2 * abstention_precision * abstention_recall) / (abstention_precision + abstention_recall)
            if (abstention_precision + abstention_recall) > 0 and tp_abstain > 0
            else 0.0
        )

    return {
        "claim_support_rate": round(claim_support_rate, 4),
        "contradiction_rate": round(contradiction_rate, 4),
        "abstention_precision": round(abstention_precision, 4),
        "abstention_recall": round(abstention_recall, 4),
        "abstention_f1": round(abstention_f1, 4),
        "total_claims_evaluated": total_claims,
    }
