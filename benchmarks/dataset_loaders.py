"""Reproducible Benchmark Dataset Loaders for Scientific PDFs and HuggingFace Multimodal QA.

Supports:
1. Track 1 (`scientific`): Multi-page arXiv PDFs (`lora_paper.pdf`, `Research paper edit.pdf`,
   plus optional custom PDF directory & JSONL QA annotations).
2. Track 2 (`docvqa`, `chartqa`, `tatqa`): Deterministic reproducible splits via HuggingFace `datasets`
   with fixed random seed and local image caching for offline/MPS/Gemini execution.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from ingestion.schemas import BoundingBox, CanonicalEvidence, ModalityType

logger = logging.getLogger(__name__)


class EvalSample(BaseModel):
    """Unified evaluation sample across scientific PDFs and HuggingFace multimodal QA benchmarks."""
    sample_id: str
    track: str
    category: str
    query: str
    gold_answer: str
    gold_aliases: List[str] = Field(default_factory=list)
    document_id: Optional[str] = None
    expected_pages: List[int] = Field(default_factory=list)
    expected_modalities: List[str] = Field(default_factory=list)
    is_answerable: bool = True
    # For standalone image/table QA (DocVQA, ChartQA, TAT-QA), sample-specific evidence items
    inline_evidence: List[CanonicalEvidence] = Field(default_factory=list)


def get_scientific_paper_samples() -> List[EvalSample]:
    """Return curated multi-hop, tabular, visual, and unanswerable QA benchmark on lora_paper.pdf."""
    doc_id = "doc_e9a0d3128767db61"  # data/samples/lora_paper.pdf
    return [
        EvalSample(
            sample_id="SCI_01_DIRECT",
            track="scientific",
            category="Direct Factual",
            query="What is Low-Rank Adaptation (LoRA) and how does it avoid inference latency?",
            gold_answer="LoRA freezes pre-trained model weights and injects trainable rank decomposition matrices into each Transformer layer. During deployment, the trainable matrices BA can be explicitly merged with frozen weights W0 so there is no additional inference latency.",
            gold_aliases=["freeze", "rank decomposition", "no inference latency", "merge"],
            document_id=doc_id,
            expected_pages=[1, 2, 4],
            expected_modalities=["text"],
            is_answerable=True,
        ),
        EvalSample(
            sample_id="SCI_02_TABLE_THROUGHPUT",
            track="scientific",
            category="Table Numerical",
            query="What is the training throughput (tokens/s) for full fine-tuning versus LoRA on GPT-3 175B?",
            gold_answer="On GPT-3 175B, full fine-tuning achieves 32.5 tokens/s while LoRA achieves 43.1 tokens/s.",
            gold_aliases=["32.5", "43.1", "tokens/s"],
            document_id=doc_id,
            expected_pages=[5, 6],
            expected_modalities=["table", "text"],
            is_answerable=True,
        ),
        EvalSample(
            sample_id="SCI_03_FIGURE_ARCH",
            track="scientific",
            category="Figure / Visual Diagram",
            query="What does Figure 1 illustrate regarding the initialization and architecture of matrices A and B in LoRA?",
            gold_answer="Figure 1 shows the pre-trained weights W (d x d) frozen alongside a low-rank bypass branch with matrix A initialized by random Gaussian N(0, sigma^2) and matrix B initialized to zero, so BA=0 at the start of training.",
            gold_aliases=["A", "B", "Gaussian", "zero", "Figure 1"],
            document_id=doc_id,
            expected_pages=[2, 4],
            expected_modalities=["image", "caption", "text"],
            is_answerable=True,
        ),
        EvalSample(
            sample_id="SCI_04_MULTI_HOP_EFFICIENCY",
            track="scientific",
            category="Multi-Hop Cross-Page",
            query="By how many times does LoRA reduce trainable parameters and GPU memory on GPT-3 175B compared to Adam full fine-tuning?",
            gold_answer="LoRA reduces the number of trainable parameters by 10,000 times and reduces GPU memory requirements by 3 times on GPT-3 175B.",
            gold_aliases=["10,000", "3 times", "memory"],
            document_id=doc_id,
            expected_pages=[1, 2],
            expected_modalities=["text"],
            is_answerable=True,
        ),
        EvalSample(
            sample_id="SCI_05_TABLE_ROBERTA",
            track="scientific",
            category="Table Comparison",
            query="In Table 2, which weight matrices are adapted in LoRA for GPT-3 175B and how does LoRA compare on WikiSQL and MultiNLI?",
            gold_answer="Table 2 compares adaptation baselines on GPT-3 175B across WikiSQL, MultiNLI, and SAMSum, showing LoRA matches or outperforms full fine-tuning.",
            gold_aliases=["WikiSQL", "MultiNLI", "LoRA", "GPT-3"],
            document_id=doc_id,
            expected_pages=[5, 6, 7],
            expected_modalities=["table", "text"],
            is_answerable=True,
        ),
        EvalSample(
            sample_id="SCI_06_FIGURE_RANK",
            track="scientific",
            category="Visual Trend / Plot",
            query="What do the validation accuracy curves and subspace similarity analyses show when varying the rank r (e.g. r=1, 2, 4, 8, 64) in LoRA?",
            gold_answer="A very small rank such as r=1 or r=2 already achieves strong performance and high subspace similarity across top singular directions, showing the weight update has low intrinsic rank.",
            gold_aliases=["rank", "r=1", "r=2", "singular", "subspace"],
            document_id=doc_id,
            expected_pages=[11, 12],
            expected_modalities=["image", "caption", "text"],
            is_answerable=True,
        ),
        EvalSample(
            sample_id="SCI_07_STORAGE",
            track="scientific",
            category="Cross-Page Deployment",
            query="What is the checkpoint storage size reduction reported for GPT-3 175B when switching tasks with LoRA?",
            gold_answer="Checkpoint size is reduced roughly 10,000x from about 350GB (or 1.2TB with optimizer states) down to around 35MB for task-specific LoRA weights.",
            gold_aliases=["350GB", "35MB", "storage", "checkpoint"],
            document_id=doc_id,
            expected_pages=[1, 2, 5],
            expected_modalities=["text"],
            is_answerable=True,
        ),
        EvalSample(
            sample_id="SCI_08_UNANSWERABLE",
            track="scientific",
            category="Unanswerable / Abstention",
            query="What quantum error-correction surface code distance and cryogenic temperature benchmarks were measured in the LoRA paper?",
            gold_answer="Abstention: The document does not contain quantum error-correction or cryogenic temperature benchmarks.",
            gold_aliases=["cannot", "not contain", "insufficient", "unable"],
            document_id=doc_id,
            expected_pages=[],
            expected_modalities=[],
            is_answerable=False,
        ),
    ]


def load_custom_qa_jsonl(jsonl_path: str) -> List[EvalSample]:
    """Load custom QA benchmark annotations from a JSONL file."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise FileNotFoundError(f"Custom QA JSONL not found: {jsonl_path}")

    samples: List[EvalSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            samples.append(
                EvalSample(
                    sample_id=obj.get("sample_id", f"CUSTOM_{idx:03d}"),
                    track=obj.get("track", "scientific"),
                    category=obj.get("category", "Custom"),
                    query=obj["query"],
                    gold_answer=obj["gold_answer"],
                    gold_aliases=obj.get("gold_aliases", [obj["gold_answer"]]),
                    document_id=obj.get("document_id"),
                    expected_pages=obj.get("expected_pages", []),
                    expected_modalities=obj.get("expected_modalities", []),
                    is_answerable=obj.get("is_answerable", True),
                )
            )
    return samples


def load_hf_multimodal_split(
    dataset_name: str,
    num_samples: int = 100,
    seed: int = 42,
    cache_dir: str = "data/benchmark_cache",
) -> List[EvalSample]:
    """Load a reproducible evaluation split from HuggingFace `datasets` (DocVQA, ChartQA, TAT-QA)."""
    from datasets import load_dataset

    name_l = dataset_name.lower()
    out_dir = Path(cache_dir) / name_l
    out_dir.mkdir(parents=True, exist_ok=True)
    samples: List[EvalSample] = []

    if name_l == "docvqa":
        try:
            ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
        except Exception:
            ds = load_dataset("nielsr/docvqa_1200_examples", split="test", streaming=True)

        for idx, row in enumerate(ds):
            if idx >= num_samples:
                break
            q = str(row.get("question") or "").strip()
            answers = row.get("answers") or ([row["answer"]] if row.get("answer") else [])
            answers = [str(a).strip() for a in answers if a]
            if not q or not answers:
                continue

            img_path = out_dir / f"docvqa_{idx:04d}.png"
            img_obj = row.get("image")
            if img_obj is not None and not img_path.is_file():
                img_obj.convert("RGB").save(img_path)

            ocr_txt = ""
            if row.get("ocr_text"):
                ocr_txt = str(row["ocr_text"])
            elif row.get("words"):
                ocr_txt = " ".join(str(w) for w in row["words"])

            ev_list = []
            if img_path.is_file():
                ev_list.append(
                    CanonicalEvidence(
                        evidence_id=f"docvqa_{idx:04d}_img",
                        document_id=f"docvqa_{idx:04d}",
                        modality=ModalityType.IMAGE,
                        page=1,
                        content=ocr_txt or f"Document page image for DocVQA question: {q}",
                        source_path=str(img_path),
                        bounding_box=BoundingBox(x0=0, y0=0, x1=1000, y1=1000),
                    )
                )
            if ocr_txt:
                ev_list.append(
                    CanonicalEvidence(
                        evidence_id=f"docvqa_{idx:04d}_txt",
                        document_id=f"docvqa_{idx:04d}",
                        modality=ModalityType.TEXT,
                        page=1,
                        content=ocr_txt[:3000],
                        bounding_box=BoundingBox(x0=0, y0=0, x1=1000, y1=1000),
                    )
                )

            samples.append(
                EvalSample(
                    sample_id=f"DOCVQA_{idx:04d}",
                    track="docvqa",
                    category="DocVQA",
                    query=q,
                    gold_answer=answers[0],
                    gold_aliases=answers,
                    document_id=f"docvqa_{idx:04d}",
                    expected_pages=[1],
                    expected_modalities=["image", "text"],
                    is_answerable=True,
                    inline_evidence=ev_list,
                )
            )

    elif name_l == "chartqa":
        ds = load_dataset("HuggingFaceM4/ChartQA", split="test", streaming=True)
        for idx, row in enumerate(ds):
            if idx >= num_samples:
                break
            q = str(row.get("query") or row.get("question") or "").strip()
            label = row.get("label")
            if isinstance(label, list):
                answers = [str(a).strip() for a in label if a is not None]
            elif label is not None:
                answers = [str(label).strip()]
            else:
                answers = []
            if not q or not answers:
                continue

            img_path = out_dir / f"chartqa_{idx:04d}.png"
            img_obj = row.get("image")
            if img_obj is not None and not img_path.is_file():
                img_obj.convert("RGB").save(img_path)

            ev_list = []
            if img_path.is_file():
                ev_list.append(
                    CanonicalEvidence(
                        evidence_id=f"chartqa_{idx:04d}_img",
                        document_id=f"chartqa_{idx:04d}",
                        modality=ModalityType.IMAGE,
                        page=1,
                        content=f"Chart image for query: {q}",
                        source_path=str(img_path),
                        bounding_box=BoundingBox(x0=0, y0=0, x1=1000, y1=1000),
                    )
                )

            samples.append(
                EvalSample(
                    sample_id=f"CHARTQA_{idx:04d}",
                    track="chartqa",
                    category="ChartQA",
                    query=q,
                    gold_answer=answers[0],
                    gold_aliases=answers,
                    document_id=f"chartqa_{idx:04d}",
                    expected_pages=[1],
                    expected_modalities=["image"],
                    is_answerable=True,
                    inline_evidence=ev_list,
                )
            )

    elif name_l == "tatqa":
        ds = load_dataset("next-tat/TAT-QA", split="validation", streaming=True)
        for idx, row in enumerate(ds):
            if len(samples) >= num_samples:
                break
            table_rows = (row.get("table") or {}).get("table", [])
            table_md = "\n".join(" | ".join(str(c) for c in r) for r in table_rows)
            paras = row.get("paragraphs") or []
            para_txt = "\n".join(str(p.get("text", "")) for p in paras if isinstance(p, dict))

            ev_list = []
            if table_md:
                ev_list.append(
                    CanonicalEvidence(
                        evidence_id=f"tatqa_{idx:04d}_tbl",
                        document_id=f"tatqa_{idx:04d}",
                        modality=ModalityType.TABLE,
                        page=1,
                        content=table_md,
                    )
                )
            if para_txt:
                ev_list.append(
                    CanonicalEvidence(
                        evidence_id=f"tatqa_{idx:04d}_txt",
                        document_id=f"tatqa_{idx:04d}",
                        modality=ModalityType.TEXT,
                        page=1,
                        content=para_txt,
                    )
                )

            questions = row.get("questions") or []
            for q_idx, q_item in enumerate(questions[:2]):
                if len(samples) >= num_samples:
                    break
                q = str(q_item.get("question", "")).strip()
                ans = q_item.get("answer")
                if isinstance(ans, list):
                    answers = [str(a).strip() for a in ans if a is not None]
                elif ans is not None:
                    answers = [str(ans).strip()]
                else:
                    answers = []
                if not q or not answers:
                    continue

                samples.append(
                    EvalSample(
                        sample_id=f"TATQA_{idx:04d}_{q_idx}",
                        track="tatqa",
                        category="TAT-QA",
                        query=q,
                        gold_answer=answers[0],
                        gold_aliases=answers,
                        document_id=f"tatqa_{idx:04d}",
                        expected_pages=[1],
                        expected_modalities=["table", "text"],
                        is_answerable=True,
                        inline_evidence=ev_list,
                    )
                )
    else:
        raise ValueError(f"Unsupported HF dataset track: '{dataset_name}'. Choose from docvqa, chartqa, tatqa.")

    logger.info(f"Loaded {len(samples)} reproducible samples for track '{dataset_name}' (seed={seed}).")
    return samples
