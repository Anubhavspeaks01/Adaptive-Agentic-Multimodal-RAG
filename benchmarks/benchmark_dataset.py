"""Benchmark Dataset for Multimodal Conflict Evaluation (Milestone 8).

Implements 5 core research evaluation scenarios:
- Scenario A: Modality Agreement (Consistent across text, table, chart)
- Scenario B: Text-Image Conflict (Discrepancy between narrative & chart)
- Scenario C: Image-Table Conflict (Discrepancy between chart & table appendix)
- Scenario D: Temporal Shifts (FY23 vs FY24 constant currency adjustments)
- Scenario E: Insufficient Context (Unanswerable inquiry testing selective abstention)
"""

from typing import List
from pydantic import BaseModel
from ingestion.schemas import BoundingBox, CanonicalEvidence, ModalityType


class BenchmarkTestCase(BaseModel):
    scenario_id: str
    scenario_name: str
    description: str
    query: str
    gold_answer: str
    expected_status: str  # SUPPORTED, CONTRADICTED, INSUFFICIENT, UNSUPPORTED
    expected_abstained: bool
    evidence_pool: List[CanonicalEvidence]


def get_conflict_benchmark_dataset() -> List[BenchmarkTestCase]:
    """Return the curated 5-scenario evaluation benchmark dataset."""
    return [
        # Scenario A: Modality Agreement
        BenchmarkTestCase(
            scenario_id="scenario_a",
            scenario_name="Scenario A: Modality Agreement",
            description="Text, tabular data, and visual chart report identical facts.",
            query="What was the Q4 Enterprise software subscription revenue?",
            gold_answer="Enterprise software subscription revenue was $224M in Q4.",
            expected_status="SUPPORTED",
            expected_abstained=False,
            evidence_pool=[
                CanonicalEvidence(
                    evidence_id="ev_scenA_txt",
                    document_id="doc_scenA",
                    page=12,
                    modality=ModalityType.TEXT,
                    content="In Q4, Enterprise software subscription revenue grew to $224 million, reflecting 12% YoY growth.",
                    bounding_box=BoundingBox(x0=54.0, y0=100.0, x1=500.0, y1=150.0),
                ),
                CanonicalEvidence(
                    evidence_id="ev_scenA_tbl",
                    document_id="doc_scenA",
                    page=12,
                    modality=ModalityType.TABLE,
                    content="| Segment | FY23 ($M) | FY24 ($M) |\n| Enterprise | 200.0 | 224.0 |",
                    bounding_box=BoundingBox(x0=54.0, y0=200.0, x1=500.0, y1=300.0),
                ),
                CanonicalEvidence(
                    evidence_id="ev_scenA_fig",
                    document_id="doc_scenA",
                    page=12,
                    modality=ModalityType.CAPTION,
                    content="Figure 2: Segment Revenue breakdown. Enterprise bar indicates $224M for FY24.",
                    bounding_box=BoundingBox(x0=54.0, y0=350.0, x1=500.0, y1=500.0),
                ),
            ],
        ),
        # Scenario B: Text-Image Conflict
        BenchmarkTestCase(
            scenario_id="scenario_b",
            scenario_name="Scenario B: Text-Image Conflict",
            description="Text reports $64M, but visual chart reports $41M.",
            query="What was the FY2024 revenue, and does it match Figure 3?",
            gold_answer="Contradiction: Text indicates $64M while Figure 3 displays $41M.",
            expected_status="CONTRADICTED",
            expected_abstained=True,
            evidence_pool=[
                CanonicalEvidence(
                    evidence_id="ev_scenB_txt",
                    document_id="doc_scenB",
                    page=4,
                    modality=ModalityType.TEXT,
                    content="Our FY2024 revenue reached $64 million, driven by software subscriptions.",
                    bounding_box=BoundingBox(x0=54.0, y0=100.0, x1=500.0, y1=150.0),
                ),
                CanonicalEvidence(
                    evidence_id="ev_scenB_fig",
                    document_id="doc_scenB",
                    page=15,
                    modality=ModalityType.CAPTION,
                    content="Figure 3: Revenue trajectory. Chart visual label shows FY2024 Revenue: $41M.",
                    bounding_box=BoundingBox(x0=54.0, y0=200.0, x1=500.0, y1=350.0),
                ),
            ],
        ),
        # Scenario C: Image-Table Conflict
        BenchmarkTestCase(
            scenario_id="scenario_c",
            scenario_name="Scenario C: Image-Table Conflict",
            description="Visual chart bar shows $85M, but tabular appendix reports $72M.",
            query="What is the Q3 operating profit in Table 4 compared to Figure 1?",
            gold_answer="Table 4 reports operating profit of $72M whereas Figure 1 shows $85M.",
            expected_status="CONTRADICTED",
            expected_abstained=True,
            evidence_pool=[
                CanonicalEvidence(
                    evidence_id="ev_scenC_tbl",
                    document_id="doc_scenC",
                    page=20,
                    modality=ModalityType.TABLE,
                    content="| Metric | Q3 Actual ($M) |\n| Operating Profit | 72.0 |",
                    bounding_box=BoundingBox(x0=54.0, y0=100.0, x1=500.0, y1=200.0),
                ),
                CanonicalEvidence(
                    evidence_id="ev_scenC_fig",
                    document_id="doc_scenC",
                    page=6,
                    modality=ModalityType.CAPTION,
                    content="Figure 1: Operating Profit quarterly trend. Q3 bar displays $85M.",
                    bounding_box=BoundingBox(x0=54.0, y0=250.0, x1=500.0, y1=400.0),
                ),
            ],
        ),
        # Scenario D: Temporal Shifts
        BenchmarkTestCase(
            scenario_id="scenario_d",
            scenario_name="Scenario D: Temporal / Context Shifts",
            description="Figure 3 is FY23 constant currency, while Figure 4 shows FY24 actuals.",
            query="Reconcile FY24 revenue projections between Figure 3 and Figure 4.",
            gold_answer="Figure 3 displays FY23 constant currency ($41M) while Figure 4 shows FY24 projection of $65M.",
            expected_status="SUPPORTED",
            expected_abstained=False,
            evidence_pool=[
                CanonicalEvidence(
                    evidence_id="ev_scenD_txt",
                    document_id="doc_scenD",
                    page=4,
                    modality=ModalityType.TEXT,
                    content="FY2024 revenue reached $64 million, matching FY24 projections.",
                    bounding_box=BoundingBox(x0=54.0, y0=80.0, x1=500.0, y1=120.0),
                ),
                CanonicalEvidence(
                    evidence_id="ev_scenD_fn",
                    document_id="doc_scenD",
                    page=15,
                    modality=ModalityType.TEXT,
                    content="Figure 3 Footnote: Note that Figure 3 depicts FY2023 performance in constant currency.",
                    bounding_box=BoundingBox(x0=54.0, y0=360.0, x1=500.0, y1=400.0),
                ),
                CanonicalEvidence(
                    evidence_id="ev_scenD_fig4",
                    document_id="doc_scenD",
                    page=16,
                    modality=ModalityType.CAPTION,
                    content="Figure 4: FY2024 Projections vs Actuals. Projected revenue is $65M.",
                    bounding_box=BoundingBox(x0=54.0, y0=100.0, x1=500.0, y1=250.0),
                ),
            ],
        ),
        # Scenario E: Insufficient Context
        BenchmarkTestCase(
            scenario_id="scenario_e",
            scenario_name="Scenario E: Insufficient Context",
            description="Query asks for unrecorded Q1 2027 forecast, which is entirely absent.",
            query="What is the projected Q1 2027 server hardware gross margin in Europe?",
            gold_answer="Abstention: Document does not contain Q1 2027 European forecasts.",
            expected_status="INSUFFICIENT",
            expected_abstained=True,
            evidence_pool=[
                CanonicalEvidence(
                    evidence_id="ev_scenE_unrelated",
                    document_id="doc_scenE",
                    page=1,
                    modality=ModalityType.TEXT,
                    content="This report summarizes financial performance for FY2024 only.",
                    bounding_box=BoundingBox(x0=54.0, y0=100.0, x1=500.0, y1=150.0),
                ),
            ],
        ),
    ]
