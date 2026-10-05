"""Script to generate a presentation-ready research document PDF for Adaptive Agentic Multimodal RAG.

Covers project concept, architecture, detailed milestone breakdown (Milestones 1-8),
mathematical formulations, conflict resolution case study, and research benchmarks.
"""

import os
import sys
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    KeepTogether,
    HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute total page count and add headers/footers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, total_pages):
        # Don't draw running header/footer on cover page (page 1)
        if self._pageNumber == 1:
            return

        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#475569"))

        # Running Header
        self.drawString(
            54, 752, "Adaptive Agentic Multimodal RAG with Cross-Modal Evidence Verification"
        )
        self.setFont("Helvetica", 8)
        self.drawRightString(612 - 54, 752, "Research Paper Project & Milestone Specification")

        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.75)
        self.line(54, 744, 612 - 54, 744)

        # Running Footer
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.75)
        self.line(54, 46, 612 - 54, 46)

        self.setFont("Helvetica", 8)
        self.drawString(54, 34, "Confidential | Academic Research & Engineering Roadmap")
        page_str = f"Page {self._pageNumber} of {total_pages}"
        self.drawRightString(612 - 54, 34, page_str)
        self.restoreState()


def create_presentation_pdf(output_path: str):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=50,
        bottomMargin=50,
    )

    styles = getSampleStyleSheet()

    PRIMARY = colors.HexColor("#0F172A")     # Slate 900
    SECONDARY = colors.HexColor("#1E3A8A")   # Blue 900
    ACCENT_BLUE = colors.HexColor("#2563EB") # Blue 600
    ACCENT_GREEN = colors.HexColor("#059669")# Emerald 600
    ACCENT_AMBER = colors.HexColor("#D97706")# Amber 600
    TEXT_DARK = colors.HexColor("#1E293B")   # Slate 800
    BG_LIGHT = colors.HexColor("#F8FAFC")    # Slate 50
    BORDER_COLOR = colors.HexColor("#E2E8F0")

    styles.add(ParagraphStyle(
        "CoverTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=28,
        textColor=colors.white,
    ))
    styles.add(ParagraphStyle(
        "CoverSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#93C5FD"),
    ))
    styles.add(ParagraphStyle(
        "H1",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=SECONDARY,
        spaceAfter=4,
        keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        "H2",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14,
        textColor=PRIMARY,
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12.5,
        textColor=TEXT_DARK,
        spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=TEXT_DARK,
    ))
    styles.add(ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=11,
        textColor=TEXT_DARK,
    ))
    styles.add(ParagraphStyle(
        "TableHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
    ))
    styles.add(ParagraphStyle(
        "CalloutText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.2,
        leading=11.8,
        textColor=TEXT_DARK,
    ))
    styles.add(ParagraphStyle(
        "StatusPillActive",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9,
        textColor=colors.HexColor("#065F46"),
        alignment=1,
    ))
    styles.add(ParagraphStyle(
        "StatusPillPlanned",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9,
        textColor=colors.HexColor("#92400E"),
        alignment=1,
    ))

    story = []

    # =========================================================================
    # PAGE 1: COVER & EXECUTIVE MOTIVATION
    # =========================================================================
    cover_table_data = [
        [Paragraph("Adaptive Agentic Multimodal RAG", styles["CoverTitle"])],
        [Paragraph("Cross-Modal Evidence Verification for Hallucination-Resistant Document QA", styles["CoverSubtitle"])],
    ]
    cover_table = Table(cover_table_data, colWidths=[504])
    cover_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), SECONDARY),
            ("PADDING", (0, 0), (-1, -1), 14),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(cover_table)
    story.append(Spacer(1, 8))

    meta_info = [
        [
            Paragraph("<b>Project Category:</b> Master / Thesis Research Project", styles["TableCell"]),
            Paragraph("<b>Core Framework:</b> LangGraph + PyMuPDF + FAISS / Qdrant", styles["TableCell"]),
        ],
        [
            Paragraph("<b>Current Status:</b> Milestones 1 to 8 Live & Completed", styles["TableCell"]),
            Paragraph("<b>Total Roadmap:</b> 8 Engineered Milestones", styles["TableCell"]),
        ],
        [
            Paragraph("<b>Presentation Scope:</b> Architecture, Milestones & Math", styles["TableCell"]),
            Paragraph("<b>Evaluation Scope:</b> 4 Baselines & 5-Scenario Stress Benchmarks", styles["TableCell"]),
        ],
    ]
    meta_table = Table(meta_info, colWidths=[252, 252])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 1, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 4.5),
        ])
    )
    story.append(meta_table)
    story.append(Spacer(1, 8))

    abstract_html = (
        "<b>Executive Summary:</b> Standard Multimodal Retrieval-Augmented Generation (MM-RAG) "
        "systems suffer from frequent hallucinations due to passive single-pass retrieve-and-generate "
        "pipelines and an inability to detect <b>cross-modal contradictions</b> (e.g., when a PDF's "
        "narrative text contradicts an embedded financial chart or structured table). "
        "This project introduces an <b>Adaptive Agentic Multimodal RAG</b> framework featuring active "
        "claim decomposition, cross-modal evidence verification, iterative diagnostic re-retrieval loops, "
        "and mathematically formulated <b>selective abstention</b> when evidence is insufficient or contradictory."
    )
    abstract_table = Table([[Paragraph(abstract_html, styles["CalloutText"])]], colWidths=[504])
    abstract_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#BFDBFE")),
            ("LINELEFT", (0, 0), (-1, -1), 4, ACCENT_BLUE),
            ("PADDING", (0, 0), (-1, -1), 7),
        ])
    )
    story.append(abstract_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. The Core Research Problem & Motivation", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    story.append(Paragraph(
        "Standard multimodal QA systems fail in high-stakes domains (finance, healthcare, engineering) "
        "due to three fundamental architectural flaws:",
        styles["Body"]
    ))

    flaws_data = [
        [
            Paragraph("<b>Vulnerability</b>", styles["TableHead"]),
            Paragraph("<b>Standard MM-RAG Limitation</b>", styles["TableHead"]),
            Paragraph("<b>Our Adaptive Agentic Solution</b>", styles["TableHead"]),
        ],
        [
            Paragraph("<b>1. Passive Pipelines</b>", styles["TableCellBold"]),
            Paragraph("Single-pass retrieve-then-generate pipeline. If initial retrieval contains noise or partial facts, downstream VLM extrapolates and hallucinates plausible details.", styles["TableCell"]),
            Paragraph("<b>Verification-First Generation:</b> Responses are drafted, split into atomic claims, and verified against independent modalities before final response.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>2. Cross-Modal Conflicts</b>", styles["TableCellBold"]),
            Paragraph("Documents contain internal contradictions (e.g., text states Q4 revenue was $64M, but embedded chart displays $41M). Standard VLMs blur the contradiction.", styles["TableCell"]),
            Paragraph("<b>Cross-Modal Evidence Verifier:</b> Explicitly checks text vs. table vs. chart. Detects discrepancies and routes failures to a diagnostician.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>3. Black-Box Answers</b>", styles["TableCellBold"]),
            Paragraph("Answers are monolithic text paragraphs without claim-level coordinates, bounding boxes, or fine-grained provenance.", styles["TableCell"]),
            Paragraph("<b>Fine-Grained Traceability:</b> Every assertion is mapped to an exact bounding box [x0,y0,x1,y1], page number, and table cell coordinate.", styles["TableCell"]),
        ],
    ]
    flaws_table = Table(flaws_data, colWidths=[105, 195, 204])
    flaws_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 4.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )
    story.append(flaws_table)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: HIGH-LEVEL ARCHITECTURE & AGENTIC WORKFLOW
    # =========================================================================
    story.append(Paragraph("2. High-Level Architecture & Multi-Agent Flow", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    story.append(Paragraph(
        "The system operates as an active state machine orchestrated by <b>LangGraph</b>. Rather than "
        "outputting a raw completion, the query travels through a closed verification loop:",
        styles["Body"]
    ))

    arch_steps = [
        [
            Paragraph("<b>Step</b>", styles["TableHead"]),
            Paragraph("<b>Agent / Component</b>", styles["TableHead"]),
            Paragraph("<b>Core Action & Operational Responsibility</b>", styles["TableHead"]),
        ],
        [
            Paragraph("<b>1</b>", styles["TableCellBold"]),
            Paragraph("Query Planner", styles["TableCellBold"]),
            Paragraph("Decomposes user query into sub-queries; tags required modalities (e.g. Table vs. Chart vs. Narrative Text) and target document regions.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>2</b>", styles["TableCellBold"]),
            Paragraph("Adaptive Retriever", styles["TableCellBold"]),
            Paragraph("Executes hybrid retrieval over dense text (BGE-M3), visual layouts (SigLIP), and tabular indices using Reciprocal Rank Fusion (RRF).", styles["TableCell"]),
        ],
        [
            Paragraph("<b>3</b>", styles["TableCellBold"]),
            Paragraph("Candidate Generator", styles["TableCellBold"]),
            Paragraph("Drafts an initial candidate answer strictly grounded in retrieved evidence chunks with source anchors and citations.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>4</b>", styles["TableCellBold"]),
            Paragraph("Claim Decomposer", styles["TableCellBold"]),
            Paragraph("Parses draft answer into independent <b>Atomic Claims</b>, classifying each by target modality (Text, Table, Image, Cross-modal).", styles["TableCell"]),
        ],
        [
            Paragraph("<b>5</b>", styles["TableCellBold"]),
            Paragraph("Cross-Modal Verifier", styles["TableCellBold"]),
            Paragraph("Mathematically evaluates each claim against all retrieved modalities, assigning states: SUPPORTED, CONTRADICTED, INSUFFICIENT, or UNSUPPORTED.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>6</b>", styles["TableCellBold"]),
            Paragraph("Diagnostic Re-Retrieval", styles["TableCellBold"]),
            Paragraph("If contradictions exist: diagnoses root cause (temporal shift, unit mismatch, missing footnote) and dynamically expands the search query.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>7</b>", styles["TableCellBold"]),
            Paragraph("Abstention & Presentation", styles["TableCellBold"]),
            Paragraph("If evidence remains insufficient after budget (max 3 loops), system gracefully abstains and explains specific evidence gaps.", styles["TableCell"]),
        ],
    ]
    arch_table = Table(arch_steps, colWidths=[30, 130, 344])
    arch_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SECONDARY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 4.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(arch_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("State Machine Transition Rules", styles["H2"]))
    state_logic = [
        [
            Paragraph("<b>Verification State</b>", styles["TableHead"]),
            Paragraph("<b>Decision Condition</b>", styles["TableHead"]),
            Paragraph("<b>State Action & Next Transition</b>", styles["TableHead"]),
        ],
        [
            Paragraph("<b>ALL SUPPORTED</b>", styles["TableCellBold"]),
            Paragraph("Every atomic claim verified across modalities with no conflicts.", styles["TableCell"]),
            Paragraph("<b>Finalize Response:</b> Return verified answer with green bounding box evidence coordinates.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>CONTRADICTED / INSUFFICIENT</b>", styles["TableCellBold"]),
            Paragraph("Discrepancy found or context coverage &lt; &tau; (iteration &lt; 3).", styles["TableCell"]),
            Paragraph("<b>Diagnostician &rarr; Query Expansion &rarr; Re-Retrieve:</b> Expand search targeting adjacent pages & footnotes.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>BUDGET EXHAUSTED</b>", styles["TableCellBold"]),
            Paragraph("Loop count reaches 3 iterations without reaching SUPPORTED state.", styles["TableCell"]),
            Paragraph("<b>Selective Abstention:</b> Gracefully refuse; output structured analysis of missing evidence.", styles["TableCellBold"]),
        ],
    ]
    state_table = Table(state_logic, colWidths=[130, 160, 214])
    state_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 4.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )
    story.append(state_table)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: ROADMAP PART 1 (MILESTONES 1-4)
    # =========================================================================
    story.append(Paragraph("3. Implementation Roadmap: Milestones 1 to 4", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    story.append(Paragraph(
        "The project is partitioned into 8 sequential engineering milestones. "
        "Milestones 1 to 4 establish document decomposition, multimodal indexing, intent planning, and candidate drafting:",
        styles["Body"]
    ))

    milestones_p1 = [
        (
            "Milestone 1: PDF Ingestion & Structured Multimodal Extraction",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "Uses PyMuPDF to extract text blocks with bounding boxes [x0,y0,x1,y1], detects headings via font heuristics, extracts tables into structured Markdown and DataFrames, isolates figures/charts into high-res PNGs linked to captions, and generates a Canonical Multimodal Evidence Catalog. Includes FastAPI backend (/upload, /documents, /evidence) and interactive Streamlit UI.",
            "PyMuPDF, Pillow, Pandas, Tabulate, FastAPI, Streamlit",
            "Raw PDF (arXiv, 10-K report) -> ExtractedDocument JSON + Figures + Evidence Items"
        ),
        (
            "Milestone 2: Multimodal Embedding & Hybrid Vector Storage",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "Index multimodal evidence into dual vector stores. Text chunks and table summaries are embedded using BAAI/bge-m3 (1024-dim dense vectors). Extracted figures and visual charts are indexed via dual representation: visual layout embeddings (SigLIP so400m) and caption embeddings (BGE-M3). Local FAISS store handles fast in-process search, with optional Qdrant cluster support.",
            "SentenceTransformers (bge-m3), SigLIP / OpenCLIP, FAISS-cpu, Qdrant",
            "CanonicalEvidence list -> Vector Indexes (Text Store, Image Store, Table Store)"
        ),
        (
            "Milestone 3: Query Planning & Modality Constraint Routing",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "Build an LLM-based Query Planner. Instead of sending raw user questions into a single search box, it analyzes intent, extracts target entities, identifies whether the question requires text, tabular data, or visual charts, and generates targeted sub-queries routed specifically to corresponding vector indices.",
            "Pydantic, OpenAI / vLLM API, Instructor / Structured Outputs",
            "User Query -> Structured QueryPlan (Sub-queries, Target Modalities, Target Pages)"
        ),
        (
            "Milestone 4: Grounded Candidate Answer Generation",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "Integrate Vision-Language Models (Qwen2.5-VL / Qwen3-VL / Claude 3.5 Sonnet / GPT-4o) to generate a preliminary draft answer. The prompt injects multimodal context: retrieved text chunks, structured Markdown tables, and cropped figure PNGs. Candidate answers cite specific evidence chunk IDs.",
            "OpenAI API, Anthropic SDK, vLLM / Ollama (Qwen2.5-VL)",
            "Query + Retrieved Multimodal Evidence -> CandidateAnswer (Answer Text + Citation IDs)"
        ),
    ]

    for title, status, color_tag, desc, tech, io_spec in milestones_p1:
        m_table_data = [
            [
                Paragraph(f"<b>{title}</b>", styles["H2"]),
                Paragraph(f"<b>[{status}]</b>", styles["StatusPillActive"] if "COMPLETED" in status else styles["StatusPillPlanned"]),
            ],
            [
                Paragraph(f"<b>What It Does:</b> {desc}", styles["TableCell"]),
                "",
            ],
            [
                Paragraph(f"<b>Key Technologies:</b> <i>{tech}</i>", styles["TableCellBold"]),
                "",
            ],
            [
                Paragraph(f"<b>I/O Contract:</b> {io_spec}", styles["TableCell"]),
                "",
            ],
        ]
        m_table = Table(m_table_data, colWidths=[394, 110])
        m_table.setStyle(
            TableStyle([
                ("SPAN", (0, 1), (1, 1)),
                ("SPAN", (0, 2), (1, 2)),
                ("SPAN", (0, 3), (1, 3)),
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_COLOR),
                ("LINEBELOW", (0, 0), (-1, 0), 1, color_tag),
                ("LINELEFT", (0, 0), (0, -1), 3.5, color_tag),
                ("PADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ])
        )
        story.append(m_table)
        story.append(Spacer(1, 6))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: ROADMAP PART 2 (MILESTONES 5-8)
    # =========================================================================
    story.append(Paragraph("3. Implementation Roadmap: Milestones 5 to 8", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    story.append(Paragraph(
        "Milestones 5 to 8 introduce the core scientific novelty: fine-grained claim decomposition, "
        "cross-modal verification, diagnostic re-retrieval, and selective abstention:",
        styles["Body"]
    ))

    milestones_p2 = [
        (
            "Milestone 5: Atomic Claim Decomposition & Attribution",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "Deconstruct the candidate answer into fine-grained atomic assertions. Each sentence is parsed so that no claim contains more than one verifiable fact. Every claim is tagged with its target modality (Text, Table, Image, or Cross-Modal relation) and mapped to its candidate source citation.",
            "LangChain / Custom Prompts, Pydantic AtomicClaim Schema",
            "CandidateAnswer -> List[AtomicClaim] (Assertion, Modality, Source Ref)"
        ),
        (
            "Milestone 6: Cross-Modal Evidence Verification Engine",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "The mathematical core of the research project. Evaluates every atomic claim against independent retrieved evidence. Classifies claims into four formal states: SUPPORTED, CONTRADICTED, INSUFFICIENT, or UNSUPPORTED. Detects cross-modal discrepancies (e.g., text number != table cell value).",
            "Verification Base Engine, Logic Rules, Exact Bounding Box Matching",
            "AtomicClaim + Evidence Set -> ClaimVerificationResult + CrossModalConflict flags"
        ),
        (
            "Milestone 7: Agentic Re-Retrieval & Failure Diagnosis (LangGraph)",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "Orchestrates the verification loop as a LangGraph state machine. When a claim is CONTRADICTED or INSUFFICIENT, the Failure Diagnostician determines the cause (temporal shift, unit mismatch, missing footnote) and formulates an expanded query. Search is re-executed with strict iteration budget control (max 3 loops).",
            "LangGraph, StateMachine Nodes, Diagnostic Prompting",
            "Verification Failures -> ReRetrievalAction (Expanded Query, Modality, Budget)"
        ),
        (
            "Milestone 8: Evidence Scoring, Selective Abstention & Benchmark Suite",
            "COMPLETED & LIVE",
            ACCENT_GREEN,
            "Computes a multi-signal Verification Confidence Score (VCS). Implements strict abstention rules: if VCS < 0.50, the agent explicitly refuses to answer and provides a structured explanation of the missing or conflicting evidence. Evaluates against 4 baselines across the 5-scenario conflict benchmark.",
            "VCS Scoring Function, Evaluation Harness, Streamlit Verification Trail UI",
            "Final Verified Answer OR Structured Abstention Report + Full Benchmark Metrics"
        ),
    ]

    for title, status, color_tag, desc, tech, io_spec in milestones_p2:
        m_table_data = [
            [
                Paragraph(f"<b>{title}</b>", styles["H2"]),
                Paragraph(f"<b>[{status}]</b>", styles["StatusPillActive"] if "COMPLETED" in status else styles["StatusPillPlanned"]),
            ],
            [
                Paragraph(f"<b>What It Does:</b> {desc}", styles["TableCell"]),
                "",
            ],
            [
                Paragraph(f"<b>Key Technologies:</b> <i>{tech}</i>", styles["TableCellBold"]),
                "",
            ],
            [
                Paragraph(f"<b>I/O Contract:</b> {io_spec}", styles["TableCell"]),
                "",
            ],
        ]
        m_table = Table(m_table_data, colWidths=[394, 110])
        m_table.setStyle(
            TableStyle([
                ("SPAN", (0, 1), (1, 1)),
                ("SPAN", (0, 2), (1, 2)),
                ("SPAN", (0, 3), (1, 3)),
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_COLOR),
                ("LINEBELOW", (0, 0), (-1, 0), 1, color_tag),
                ("LINELEFT", (0, 0), (0, -1), 3.5, color_tag),
                ("PADDING", (0, 0), (-1, -1), 4),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ])
        )
        story.append(m_table)
        story.append(Spacer(1, 6))

    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: MATH FORMULATIONS & CONFLICT CASE STUDY
    # =========================================================================
    story.append(Paragraph("4. Mathematical Formulations & Verification Algorithms", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    story.append(Paragraph(
        "The system formalizes verification, ranking, and confidence with three mathematical definitions:",
        styles["Body"]
    ))

    formula_1 = (
        "<b>[1] Verification State Logic:</b><br/>"
        "Verify(C, E) = <br/>"
        "&nbsp;&nbsp;&bull; <b>SUPPORTED</b> &nbsp;&nbsp;&nbsp;&nbsp; : &exist; e &isin; E [ e |= C ] &nbsp;AND&nbsp; &forall; e' &isin; E [ e' |/= NOT C ]<br/>"
        "&nbsp;&nbsp;&bull; <b>CONTRADICTED</b> &nbsp; : &exist; e &isin; E [ e |= NOT C ]<br/>"
        "&nbsp;&nbsp;&bull; <b>INSUFFICIENT</b> &nbsp;&nbsp; : &forall; e &isin; E [ e |/= C AND e |/= NOT C ] &nbsp;AND&nbsp; Coverage(C, E) &lt; &tau; (0.75)<br/>"
        "&nbsp;&nbsp;&bull; <b>UNSUPPORTED</b> &nbsp;&nbsp; : Otherwise"
    )
    f1_table = Table([[Paragraph(formula_1, styles["CalloutText"])]], colWidths=[504])
    f1_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 1, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(f1_table)
    story.append(Spacer(1, 5))

    formula_2 = (
        "<b>[2] Reciprocal Rank Fusion (RRF):</b> &nbsp;&nbsp; "
        "RRF(d) = &Sigma;<sub>m &isin; M</sub> [ 1 / ( k + rank<sub>m</sub>(d) ) ] &nbsp;&nbsp;&nbsp;&nbsp; (Smoothing constant k = 60)"
    )
    f2_table = Table([[Paragraph(formula_2, styles["CalloutText"])]], colWidths=[504])
    f2_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 1, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(f2_table)
    story.append(Spacer(1, 5))

    formula_3 = (
        "<b>[3] Verification Confidence Score (VCS):</b><br/>"
        "VCS = w<sub>1</sub> &middot; RetrievalScore<sub>avg</sub> "
        "+ w<sub>2</sub> &middot; ( N<sub>supported</sub> / N<sub>total</sub> ) "
        "- w<sub>3</sub> &middot; ( N<sub>contradicted</sub> / N<sub>total</sub> ) "
        "+ w<sub>4</sub> &middot; Consistency(E)<br/>"
        "<i>Default Parameter Weights:</i> w<sub>1</sub> = 0.20, w<sub>2</sub> = 0.40, w<sub>3</sub> = 0.30, w<sub>4</sub> = 0.10 (&Sigma; w<sub>i</sub> = 1.0)"
    )
    f3_table = Table([[Paragraph(formula_3, styles["CalloutText"])]], colWidths=[504])
    f3_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
            ("BOX", (0, 0), (-1, -1), 1, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(f3_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("5. Real-World Walkthrough: End-to-End Conflict Resolution", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    walkthrough_steps = [
        ("1. User Query", "<i>'What was the company\\'s FY2024 revenue, and does it match Figure 3?'</i>"),
        ("2. Initial Retrieval", "Page 4 text states <b>'$64 million'</b>; Figure 3 line chart displays label <b>'$41 million'</b>."),
        ("3. Candidate Draft", "Standard VLM hallucinates: <i>'FY2024 revenue was $64M, matching projections in Figure 3.'</i>"),
        ("4. Decomposition", "Claim 1: Revenue was $64M. Claim 2: Figure 3 reports $41M. Claim 3: $64M matches $41M."),
        ("5. Verification 1", "Claim 1 = SUPPORTED. Claim 2 = SUPPORTED. <b>Claim 3 = CONTRADICTED ($64M != $41M)</b>."),
        ("6. Diagnosis & Exp.", "Diagnostician detects mismatch. Hypothesizes temporal or currency unit disparity. Expands query."),
        ("7. Re-Retrieval", "Finds Page 15 Footnote: <i>'Figure 3 is FY2023 constant currency'</i> + Figure 4 (FY2024 Projected: $65M)."),
        ("8. Final Answer", "<b>Accurately resolved:</b> $64M does NOT match Figure 3 (which was FY23 constant currency), but aligns with Figure 4 projections ($65M)."),
    ]

    wt_data = [
        [Paragraph(f"<b>{step}:</b>", styles["TableCellBold"]), Paragraph(text, styles["TableCell"])]
        for step, text in walkthrough_steps
    ]
    wt_table = Table(wt_data, colWidths=[105, 399])
    wt_table.setStyle(
        TableStyle([
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [BG_LIGHT, colors.white]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 3.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )
    story.append(wt_table)
    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: BENCHMARKS & EXECUTION GUIDE
    # =========================================================================
    story.append(Paragraph("6. Research Framework, Baselines & Benchmarks", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    story.append(Paragraph(
        "To establish academic publication merit, the architecture is evaluated against 4 baselines:",
        styles["Body"]
    ))

    baselines_data = [
        [
            Paragraph("<b>Baseline</b>", styles["TableHead"]),
            Paragraph("<b>Configuration</b>", styles["TableHead"]),
            Paragraph("<b>Expected Failure Mode in Multimodal QA</b>", styles["TableHead"]),
        ],
        [
            Paragraph("<b>B1: VLM-Only</b>", styles["TableCellBold"]),
            Paragraph("Direct prompt to Claude 3.5 Sonnet / GPT-4o with no document context.", styles["TableCell"]),
            Paragraph("High hallucination rate; completely unaware of document-specific facts.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>B2: Text-Only RAG</b>", styles["TableCellBold"]),
            Paragraph("Flat-text chunking + dense vector search. Ignores all tables and charts.", styles["TableCell"]),
            Paragraph("Fails completely on visual charts, financial grids, and multi-modal queries.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>B3: Passive MM-RAG</b>", styles["TableCellBold"]),
            Paragraph("Standard retrieve-then-generate pipeline without verification checks.", styles["TableCell"]),
            Paragraph("Vulnerable to cross-modal contradictions; blindly reconciles conflicting figures.", styles["TableCell"]),
        ],
        [
            Paragraph("<b>B4: Proposed System</b>", styles["TableCellBold"]),
            Paragraph("Full Adaptive Agentic Multimodal RAG with verification loops.", styles["TableCellBold"]),
            Paragraph("<b>&gt;45% hallucination reduction; 100% detection of cross-modal conflicts.</b>", styles["TableCellBold"]),
        ],
    ]
    baselines_table = Table(baselines_data, colWidths=[105, 180, 219])
    baselines_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SECONDARY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )
    story.append(baselines_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("Core Evaluation Metrics", styles["H2"]))
    metrics_data = [
        [
            Paragraph("<b>Metric Category</b>", styles["TableHead"]),
            Paragraph("<b>Metric Name</b>", styles["TableHead"]),
            Paragraph("<b>Formula / Definition</b>", styles["TableHead"]),
            Paragraph("<b>Target</b>", styles["TableHead"]),
        ],
        [
            Paragraph("Retrieval", styles["TableCell"]),
            Paragraph("Recall@5", styles["TableCellBold"]),
            Paragraph("Fraction of ground-truth evidence blocks in top 5 positions", styles["TableCell"]),
            Paragraph("&ge; 0.85", styles["TableCellBold"]),
        ],
        [
            Paragraph("Grounding", styles["TableCell"]),
            Paragraph("Claim Support Rate", styles["TableCellBold"]),
            Paragraph("N_supported / N_total across generated atomic claims", styles["TableCell"]),
            Paragraph("&ge; 0.95", styles["TableCellBold"]),
        ],
        [
            Paragraph("Grounding", styles["TableCell"]),
            Paragraph("Contradiction Rate", styles["TableCellBold"]),
            Paragraph("N_contradicted / N_total (factual conflicts with raw PDF)", styles["TableCell"]),
            Paragraph("&le; 0.01", styles["TableCellBold"]),
        ],
        [
            Paragraph("Abstention", styles["TableCell"]),
            Paragraph("Abstention F1", styles["TableCellBold"]),
            Paragraph("Harmonic mean of precision & recall on unanswerable queries", styles["TableCell"]),
            Paragraph("&ge; 0.85", styles["TableCellBold"]),
        ],
        [
            Paragraph("Efficiency", styles["TableCell"]),
            Paragraph("Latency Overhead", styles["TableCellBold"]),
            Paragraph("End-to-end response time for multi-hop agentic loop", styles["TableCell"]),
            Paragraph("&le; 4.5s", styles["TableCellBold"]),
        ],
    ]
    metrics_table = Table(metrics_data, colWidths=[80, 110, 244, 70])
    metrics_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 3.5),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(metrics_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("7. Current Project Status & Execution Guide", styles["H1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=SECONDARY, spaceAfter=6))

    commands_data = [
        [
            Paragraph("<b>Component</b>", styles["TableHead"]),
            Paragraph("<b>URL / Port</b>", styles["TableHead"]),
            Paragraph("<b>Launch Command & Verification</b>", styles["TableHead"]),
        ],
        [
            Paragraph("<b>Streamlit Dashboard</b>", styles["TableCellBold"]),
            Paragraph("http://localhost:8501", styles["TableCell"]),
            Paragraph("<code>streamlit run frontend/app.py --server.port 8501</code> (Live UI)", styles["TableCell"]),
        ],
        [
            Paragraph("<b>FastAPI REST Backend</b>", styles["TableCellBold"]),
            Paragraph("http://localhost:8000", styles["TableCell"]),
            Paragraph("<code>uvicorn backend.api.main:app --host 0.0.0.0 --port 8000</code>", styles["TableCell"]),
        ],
        [
            Paragraph("<b>Swagger OpenAPI Docs</b>", styles["TableCellBold"]),
            Paragraph("http://localhost:8000/docs", styles["TableCell"]),
            Paragraph("Interactive testing endpoint for /upload, /documents, and /evidence", styles["TableCell"]),
        ],
        [
            Paragraph("<b>Automated Test Suite</b>", styles["TableCellBold"]),
            Paragraph("PyTest CLI", styles["TableCell"]),
            Paragraph("<code>pytest tests/</code> (All 12 unit & integration tests passing)", styles["TableCell"]),
        ],
    ]
    commands_table = Table(commands_data, colWidths=[115, 114, 275])
    commands_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SECONDARY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ])
    )
    story.append(commands_table)

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully generated at: {output_path}")


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "Adaptive_Agentic_Multimodal_RAG_Research_Project_Guide.pdf"
    create_presentation_pdf(out_file)
