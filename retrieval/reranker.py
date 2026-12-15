"""Cross-Encoder Reranker for Multimodal Hybrid Retrieval.

Uses `BAAI/bge-reranker-base` (or configured CrossEncoder) on Apple Silicon MPS/CPU
to score (query, evidence_content) pairs after RRF fusion, with deterministic fallback.
"""

import logging
import math
import os
import re
from typing import List, Optional, Tuple

from ingestion.schemas import CanonicalEvidence
from retrieval.embeddings.text_embeddings import _allow_hf_download, _resolve_device

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
    exp_x = math.exp(max(x, -60.0))
    return exp_x / (1.0 + exp_x)


class CrossEncoderReranker:
    """Reranks fused multimodal retrieval candidates using a Cross-Encoder model."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        enabled: bool = True,
    ):
        self.model_name = model_name
        self.enabled = enabled
        self._model = None
        self._initialized = False

    def _ensure_model_loaded(self) -> None:
        if self._initialized or not self.enabled:
            return
        self._initialized = True

        if os.environ.get("DISABLE_HF_DOWNLOAD", "").lower() in ("1", "true", "yes"):
            logger.warning(f"DISABLE_HF_DOWNLOAD set; CrossEncoderReranker '{self.model_name}' using heuristic fallback.")
            return

        try:
            from sentence_transformers import CrossEncoder

            device = _resolve_device()
            try:
                self._model = CrossEncoder(self.model_name, device=device, local_files_only=True)
                logger.info(f"Loaded local CrossEncoder '{self.model_name}' on device='{device}'.")
            except Exception:
                if _allow_hf_download():
                    logger.info(f"Downloading CrossEncoder '{self.model_name}'...")
                    self._model = CrossEncoder(self.model_name, device=device)
                else:
                    self._model = None
                    logger.warning(
                        f"'{self.model_name}' not cached locally and ALLOW_HF_DOWNLOAD!=1; "
                        f"CrossEncoderReranker using heuristic blend fallback."
                    )
        except Exception as e:
            logger.warning(f"Failed to load CrossEncoder '{self.model_name}': {e}. Using fallback.")
            self._model = None

    def _format_candidate_text(self, ev: CanonicalEvidence) -> str:
        parts = []
        if ev.section:
            parts.append(f"Section: {ev.section}")
        if ev.caption:
            parts.append(f"Caption: {ev.caption}")
        if ev.content:
            parts.append(ev.content[:1500])
        return "\n".join(parts).strip()

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[CanonicalEvidence, float]],
        top_k: int = 5,
    ) -> List[Tuple[CanonicalEvidence, float]]:
        """Rerank candidates and return top_k (evidence, score) pairs normalized to [0, 1]."""
        if not candidates or not query.strip():
            return candidates[:top_k]

        if not self.enabled:
            return candidates[:top_k]

        self._ensure_model_loaded()
        if self._model is not None:
            try:
                pairs = [(query, self._format_candidate_text(ev)) for ev, _ in candidates]
                raw_scores = self._model.predict(pairs, show_progress_bar=False)

                reranked: List[Tuple[CanonicalEvidence, float]] = []
                for (ev, prior_score), raw_s in zip(candidates, raw_scores):
                    ce_prob = round(_sigmoid(float(raw_s)), 4)
                    # Text-only CrossEncoder can under-score verbose VLM image captions;
                    # weight prior multimodal hybrid score (SigLIP + BGE-M3 + BM25) higher for IMAGE evidence.
                    is_image = getattr(ev.modality, "value", str(ev.modality)) == "image"
                    w_ce, w_prior = (0.55, 0.45) if is_image else (0.80, 0.20)
                    blended = round(w_ce * ce_prob + w_prior * min(1.0, max(0.0, prior_score)), 4)
                    ev_copy = ev.model_copy(deep=True)
                    ev_copy.metadata["rerank_score"] = ce_prob
                    ev_copy.metadata["prior_hybrid_score"] = round(float(prior_score), 4)
                    reranked.append((ev_copy, blended))

                reranked.sort(key=lambda x: x[1], reverse=True)
                return reranked[:top_k]
            except Exception as e:
                logger.warning(f"CrossEncoder prediction failed: {e}. Falling back to heuristic rerank.")

        # Heuristic fallback: combine prior hybrid score with exact phrase/token overlap
        q_tokens = {t for t in re.findall(r"[a-zA-Z0-9_\-]+", query.lower()) if len(t) > 2}
        reranked_fb: List[Tuple[CanonicalEvidence, float]] = []
        for ev, prior_score in candidates:
            cand_text = self._format_candidate_text(ev).lower()
            c_tokens = set(re.findall(r"[a-zA-Z0-9_\-]+", cand_text))
            overlap = len(q_tokens.intersection(c_tokens)) / max(len(q_tokens), 1)
            blended = round(min(1.0, 0.70 * float(prior_score) + 0.30 * overlap), 4)
            ev_copy = ev.model_copy(deep=True)
            ev_copy.metadata["rerank_score"] = round(overlap, 4)
            reranked_fb.append((ev_copy, blended))

        reranked_fb.sort(key=lambda x: x[1], reverse=True)
        return reranked_fb[:top_k]
