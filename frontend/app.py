"""Streamlit UI for Adaptive Agentic Multimodal RAG.

Provides PDF upload, interactive inspection of extracted text, tables, figures,
captions, bounding boxes, and evidence traceability.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path when launched from subdirectories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from backend.services.ingestion_service import IngestionService
from config.settings import get_settings

st.set_page_config(
    page_title="Adaptive Agentic Multimodal RAG",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #1e1e24;
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #333;
        margin-bottom: 12px;
    }
    .badge-verified {
        background-color: #2e7d32;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
    }
    .badge-conflict {
        background-color: #d32f2f;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
    }
    .evidence-box {
        border-left: 4px solid #4a90e2;
        padding: 10px 14px;
        background: #151922;
        border-radius: 0 8px 8px 0;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()
service = IngestionService()

# Sidebar
with st.sidebar:
    st.title("🔬 System Config")
    st.caption("Adaptive Multimodal RAG with Cross-Modal Evidence Verification")

    st.markdown("---")
    st.subheader("Model Stack")
    st.markdown(f"**Text Embedding:** `{settings.retrieval.embedding.model_name}`")
    st.markdown(f"**VLM:** `{settings.generation.model_name}`")
    st.markdown(f"**Vector Store:** `{settings.retrieval.vector_store.type.upper()}`")
    st.markdown(f"**Max Verification Loops:** `{settings.verification.max_iterations}`")
    st.markdown(f"**Critical Confidence:** `{settings.verification.thresholds.critical}`")

    st.markdown("---")
    st.subheader("Milestone Status")
    st.success("Milestone 1: PDF Ingestion & Extraction (ACTIVE)")
    st.info("Milestone 2: BGE-M3 & FAISS (Pending)")
    st.info("Milestone 3: VLM Candidate Generation (Pending)")
    st.info("Milestone 5-8: Claims & Cross-Modal Verifier (Pending)")

    st.markdown("---")
    st.subheader("📑 Presentation PDF")
    pdf_guide_path = PROJECT_ROOT / "Adaptive_Agentic_Multimodal_RAG_Research_Project_Guide.pdf"
    if pdf_guide_path.is_file():
        with open(pdf_guide_path, "rb") as f:
            st.download_button(
                label="📥 Download Presentation PDF",
                data=f.read(),
                file_name="Adaptive_Agentic_Multimodal_RAG_Research_Project_Guide.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

# Header
st.title("Adaptive Agentic Multimodal RAG")
st.markdown(
    "*Cross-Modal Evidence Verification for Hallucination-Resistant Document Question Answering*"
)

tab_ingest, tab_evidence, tab_qa = st.tabs([
    "📄 Ingestion & Layout Explorer",
    "🔍 Multimodal Evidence Catalog",
    "💬 Agentic Question Answering",
])

# ==============================================================================
# TAB 1: Ingestion & Layout Explorer
# ==============================================================================
with tab_ingest:
    st.subheader("Upload & Decompose PDF")
    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader("Select Research Paper or Report (PDF)", type=["pdf"])
        if uploaded_file is not None:
            if st.button("Ingest Document", type="primary"):
                with st.spinner("Parsing layout, tables, figures, and hierarchy..."):
                    bytes_data = uploaded_file.read()
                    extracted_doc = service.process_pdf_upload(bytes_data, uploaded_file.name)
                    st.success(f"Successfully ingested '{uploaded_file.name}'!")
                    st.rerun()

    with col2:
        st.markdown("### Existing Documents")
        doc_list = service.list_documents()
        doc_options = {f"{d.filename} ({d.document_id})": d.document_id for d in doc_list}
        selected_label = st.selectbox("Select Ingested Document", list(doc_options.keys()) if doc_options else ["None"])
        selected_doc_id = doc_options.get(selected_label)

    if selected_doc_id:
        doc = service.get_document(selected_doc_id)
        if doc:
            st.markdown("---")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Pages", doc.metadata.num_pages)
            m2.metric("Text Blocks", len(doc.text_blocks))
            m3.metric("Tables", len(doc.tables))
            m4.metric("Figures", len(doc.figures))
            m5.metric("Evidence Units", len(doc.evidence_items))

            st.markdown("### Document Details")
            st.json({
                "document_id": doc.metadata.document_id,
                "filename": doc.metadata.filename,
                "title": doc.metadata.title,
                "is_scanned": doc.metadata.is_scanned,
                "ingestion_timestamp": doc.metadata.ingestion_timestamp,
            })

            # Sub-tabs for Text, Tables, and Figures
            sub1, sub2, sub3 = st.tabs(["📝 Text & Headings", "📊 Extracted Tables", "🖼 Extracted Figures"])

            with sub1:
                st.markdown(f"#### Extracted Layout Text Blocks ({len(doc.text_blocks)})")
                for block in doc.text_blocks[:20]:
                    with st.expander(f"Page {block.page} | {block.block_id} | Section: {block.section or 'General'} {'(HEADING)' if block.is_heading else ''}"):
                        st.write(block.text)
                        st.caption(f"Bounding Box: {block.bounding_box.coordinates} | Font Size: {block.font_size}pt")
                if len(doc.text_blocks) > 20:
                    st.info(f"Showing first 20 of {len(doc.text_blocks)} blocks.")

            with sub2:
                st.markdown(f"#### Extracted Tables ({len(doc.tables)})")
                if not doc.tables:
                    st.warning("No structured tables detected in this document.")
                for tbl in doc.tables:
                    st.markdown(f"##### Table `{tbl.table_id}` (Page {tbl.page})")
                    if tbl.caption:
                        st.markdown(f"**Caption:** *{tbl.caption}*")
                    st.markdown(tbl.markdown)
                    st.caption(f"Bounding Box: {tbl.bounding_box.coordinates} | Dimensions: {tbl.num_rows} rows x {tbl.num_cols} cols")
                    st.markdown("---")

            with sub3:
                st.markdown(f"#### Extracted Figures & Charts ({len(doc.figures)})")
                if not doc.figures:
                    st.warning("No embedded figures/charts detected in this document.")
                cols = st.columns(2)
                for i, fig in enumerate(doc.figures):
                    with cols[i % 2]:
                        st.markdown(f"##### Figure `{fig.figure_id}` (Page {fig.page})")
                        if Path(fig.image_path).is_file():
                            st.image(fig.image_path, use_container_width=True)
                        if fig.caption:
                            st.markdown(f"**Caption:** *{fig.caption}*")
                        st.caption(f"BBox: {fig.bounding_box.coordinates} | Resolution: {fig.width}x{fig.height}px")
                        st.markdown("---")

# ==============================================================================
# TAB 2: Multimodal Evidence Catalog
# ==============================================================================
with tab_evidence:
    st.subheader("Multimodal Canonical Evidence Catalog")
    if selected_doc_id:
        doc = service.get_document(selected_doc_id)
        if doc:
            modality_filter = st.multiselect(
                "Filter by Modality",
                options=["text", "table", "image", "caption"],
                default=["text", "table", "image", "caption"],
            )
            filtered_items = [e for e in doc.evidence_items if e.modality.value in modality_filter]
            st.markdown(f"Displaying **{len(filtered_items)}** evidence items matching criteria:")

            for item in filtered_items:
                with st.expander(f"[{item.modality.value.upper()}] {item.evidence_id} (Page {item.page}) - Section: {item.section or 'N/A'}"):
                    st.markdown(f"**Content / Representation:**")
                    if item.modality.value == "table":
                        st.markdown(item.content)
                    elif item.modality.value == "image" and item.source_path and Path(item.source_path).is_file():
                        st.image(item.source_path, width=400)
                        st.write(item.content)
                    else:
                        st.write(item.content)

                    if item.caption:
                        st.markdown(f"**Associated Caption:** `{item.caption}`")
                    st.caption(f"Bounding Box: {item.bounding_box.coordinates if item.bounding_box else 'None'}")
                    st.json(item.metadata)
    else:
        st.info("Select or ingest a document in Tab 1 to view evidence units.")

# ==============================================================================
# TAB 3: Agentic QA & Verification (Milestones 2-8 Preview)
# ==============================================================================
with tab_qa:
    st.subheader("Document Question Answering with Evidence Verification")
    user_query = st.text_input("Ask a question about the document:", placeholder="e.g. What was the FY2024 revenue reported in the table and chart?")

    col_btn, col_mode = st.columns([1, 2])
    with col_btn:
        run_btn = st.button("Submit Query", type="primary")
    with col_mode:
        baseline = st.selectbox("Execution Mode", [
            "Proposed System (Agentic + Cross-Modal Verification)",
            "B1: VLM Only (No RAG)",
            "B2: Text-Only RAG",
            "B3: Standard Multimodal RAG (Passive)",
        ])

    if run_btn and user_query:
        st.info(
            "Milestone 1 is currently active (Document Ingestion & Structured Evidence Extraction). "
            "Milestone 2 (BGE-M3 + FAISS indexing) and Milestone 3 (VLM Candidate Generation) are coming up next."
        )
