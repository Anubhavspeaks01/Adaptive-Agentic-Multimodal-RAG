"""BM25 Lexical Retriever for Hybrid Multimodal Search.

Provides exact term matching for acronyms, technical terms, equations, and table/figure references,
complementing dense semantic embeddings.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from ingestion.schemas import CanonicalEvidence, ModalityType


class BM25Retriever:
    """Fast in-memory BM25Okapi retriever for canonical multimodal evidence items."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.stop_words: Set[str] = {
            "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "with",
            "by", "of", "from", "that", "this", "it", "is", "was", "are", "were",
            "be", "been", "as", "what", "how", "why", "where", "when", "which",
        }

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into lowercase words, technical tokens, and alphanumeric identifiers."""
        if not text:
            return []
        tokens = re.findall(r"[a-zA-Z0-9_\-\.\$]+", text.lower())
        # Clean trailing punctuation
        cleaned = [t.strip(".,;:!?()") for t in tokens if len(t.strip(".,;:!?()")) > 1]
        return cleaned

    def score(
        self,
        query: str,
        evidence_items: List[CanonicalEvidence],
        top_k: Optional[int] = None,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Compute BM25 scores for query against a pool of canonical evidence items."""
        if not evidence_items or not query or not query.strip():
            return []

        # Tokenize query
        raw_q_tokens = self.tokenize(query)
        q_tokens = [t for t in raw_q_tokens if t not in self.stop_words]
        if not q_tokens:
            q_tokens = raw_q_tokens  # fallback if all stop words

        if not q_tokens:
            return [(it, 0.0) for it in evidence_items[:top_k]]

        # Tokenize corpus documents
        corpus: List[List[str]] = []
        for it in evidence_items:
            doc_text = f"{it.section or ''} {it.content} {it.caption or ''}"
            corpus.append(self.tokenize(doc_text))

        N = len(corpus)
        avgdl = sum(len(d) for d in corpus) / max(N, 1)

        # Document frequencies for query terms
        df: Dict[str, int] = Counter()
        for doc in corpus:
            doc_set = set(doc)
            for qt in q_tokens:
                if qt in doc_set:
                    df[qt] += 1

        # Calculate scores
        scored_results: List[Tuple[CanonicalEvidence, float]] = []
        max_score = 0.0

        for idx, doc in enumerate(corpus):
            doc_len = len(doc)
            doc_counts = Counter(doc)
            score = 0.0

            for qt in q_tokens:
                if qt in doc_counts:
                    n_qi = df.get(qt, 0)
                    # Standard BM25 IDF with smoothing
                    idf = math.log((N - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                    tf = doc_counts[qt]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(avgdl, 1.0)))
                    score += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-6)

            if score > max_score:
                max_score = score
            scored_results.append((evidence_items[idx], score))

        # Normalize scores to [0.0, 1.0]
        normalized_results: List[Tuple[CanonicalEvidence, float]] = []
        for it, raw_score in scored_results:
            norm_score = (raw_score / max_score) if max_score > 0 else 0.0
            normalized_results.append((it, round(norm_score, 4)))

        # Sort descending by BM25 score
        normalized_results.sort(key=lambda x: x[1], reverse=True)

        if top_k is not None:
            normalized_results = normalized_results[:top_k]

        return normalized_results
