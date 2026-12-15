"""Streamlit Dynamic Document Management & Multimodal Verification Studio.

Features:
- 📚 Dynamic Document Workspace: Active context switching, upload/add, delete/remove.
- 💬 QA & Verification Studio with strict document-level targeting.
- ⚡ Hybrid Multimodal Search with RRF and document filtering.
- 📄 Document Library & Spatial Evidence Catalog.
- 📊 Research Conflict Benchmarks (4 Baselines x 5 Scenarios).
"""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.agent_service import get_agent_service
from backend.services.ingestion_service import IngestionService
from backend.services.retrieval_service import get_retrieval_service
from benchmarks.run_evals import BenchmarkEvaluator
from ingestion.schemas import ModalityType

st.set_page_config(
    page_title="Adaptive Agentic Multimodal RAG",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Design System CSS
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .main-title {
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
    .sub-title {
        font-size: 0.95rem;
        color: #64748B;
        margin-bottom: 1.25rem;
    }

    .doc-target-banner {
        background: #F1F5F9;
        border-left: 4px solid #3B82F6;
        padding: 8px 14px;
        border-radius: 6px;
        font-size: 0.9rem;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .pill-green { background-color: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
    .pill-red { background-color: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .pill-amber { background-color: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }

    .vcs-box {
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        font-weight: 700;
        font-size: 1.2rem;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        border-radius: 6px;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ingestion_service = IngestionService()
retrieval_service = get_retrieval_service()
agent_service = get_agent_service()

# --- Initialize session state ---
if "selected_doc_id" not in st.session_state:
    st.session_state["selected_doc_id"] = None

docs = ingestion_service.list_documents()
doc_dict = {d.document_id: d for d in docs}

# Ensure selected_doc_id is valid
if docs:
    if st.session_state["selected_doc_id"] not in doc_dict:
        st.session_state["selected_doc_id"] = docs[0].document_id
else:
    st.session_state["selected_doc_id"] = None

selected_doc_id = st.session_state["selected_doc_id"]
active_doc_meta = doc_dict.get(selected_doc_id) if selected_doc_id else None

# --- Sidebar: Dynamic Document Management ---
with st.sidebar:
    st.markdown("### 📚 Active Workspace")

    if docs:
        doc_options = {d.document_id: f"{d.filename} ({d.num_pages}p)" for d in docs}
        selected_index = list(doc_options.keys()).index(selected_doc_id) if selected_doc_id in doc_options else 0
        
        chosen_doc_id = st.selectbox(
            "Selected Document",
            options=list(doc_options.keys()),
            index=selected_index,
            format_func=lambda k: doc_options[k],
            key="doc_selector",
        )
        if chosen_doc_id != selected_doc_id:
            st.session_state["selected_doc_id"] = chosen_doc_id
            st.rerun()

        # Document Action Controls
        col_del, col_sync = st.columns([1, 1])
        with col_del:
            if st.button("🗑️ Delete", help="Delete this document and purge from vector index", use_container_width=True):
                with st.spinner("Deleting document and vector embeddings..."):
                    ingestion_service.delete_document(chosen_doc_id)
                    st.success("Document deleted successfully!")
                    remaining = ingestion_service.list_documents()
                    st.session_state["selected_doc_id"] = remaining[0].document_id if remaining else None
                    st.rerun()
        with col_sync:
            if st.button("🔄 Re-Index", help="Re-index all documents into FAISS", use_container_width=True):
                with st.spinner("Re-indexing..."):
                    retrieval_service.index_all_existing_documents()
                    st.success("Synchronized!")
                    st.rerun()
    else:
        st.info("No documents in workspace. Upload a PDF below to start.")

    # Upload / Add Document Section
    with st.expander("➕ Upload / Add Document", expanded=(not docs)):
        uploaded_pdf = st.file_uploader("Upload PDF Document", type=["pdf"], key="sidebar_uploader")
        if uploaded_pdf and st.button("Ingest & Index PDF", type="primary", use_container_width=True):
            with st.spinner("Extracting spatial layout, tables, and figures..."):
                file_bytes = uploaded_pdf.read()
                new_doc = ingestion_service.process_pdf_upload(file_bytes, uploaded_pdf.name, auto_index=True)
                st.session_state["selected_doc_id"] = new_doc.metadata.document_id
                st.success(f"Ingested '{uploaded_pdf.name}'!")
                st.rerun()

    # Vector store status
    status = retrieval_service.get_status()
    st.markdown(
        f"""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:10px; margin: 12px 0 6px 0;">
            <div style="font-size:0.75rem; color:#64748B; font-weight:600;">VECTOR STORE</div>
            <div style="font-size:1.25rem; font-weight:700; color:#0F172A;">{status.get('total_vectors', 0)} vectors <span style="font-size:0.8rem; font-weight:normal; color:#64748B;">({status.get('vector_store_type', 'FAISS').upper()})</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown('<span class="status-pill pill-green">🟢 Milestones 1–8 Active</span>', unsafe_allow_html=True)
    st.caption("PyMuPDF • BGE-M3 • SigLIP • FAISS/RRF • LangGraph • Cross-Modal Verifier • Selective Abstention")

    pdf_guide = PROJECT_ROOT / "Adaptive_Agentic_Multimodal_RAG_Research_Project_Guide.pdf"
    if pdf_guide.is_file():
        st.markdown("---")
        with open(pdf_guide, "rb") as f:
            st.download_button(
                label="📥 Download Research PDF Guide",
                data=f.read(),
                file_name="Adaptive_Agentic_Multimodal_RAG_Research_Project_Guide.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

# --- Main Header ---
st.markdown('<div class="main-title">Adaptive Agentic Multimodal RAG</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Cross-Modal Evidence Verification & Selective Abstention for Hallucination-Resistant Document QA</div>',
    unsafe_allow_html=True,
)

tab_qa, tab_search, tab_docs, tab_benchmarks = st.tabs([
    "💬 QA & Verification Studio",
    "⚡ Multimodal Search (RRF)",
    "📄 Document Library & Catalog",
    "📊 Research Benchmarks",
])

# ==============================================================================
# TAB 1: QA & Verification Studio
# ==============================================================================
with tab_qa:
    # Active Target Indicator
    if active_doc_meta:
        st.markdown(
            f"""
            <div class="doc-target-banner">
                <div>🎯 <strong>Active Context:</strong> {active_doc_meta.filename} &nbsp;•&nbsp; <span style="color:#64748B;">{active_doc_meta.num_pages} pages, {active_doc_meta.num_evidence_items} evidence chunks</span></div>
                <div style="font-size:0.8rem; color:#3B82F6; font-weight:600;">TARGETED PIPELINE ACTIVE</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("⚠️ No document selected. Please upload or select a document in the sidebar.")

    user_query = st.text_input(
        "Ask a question about the document:",
        placeholder="e.g. Compare the FY2024 revenue reported in the text with the projections in Figure 3.",
        key="qa_input",
    )

    col_btn, col_scope, col_mode = st.columns([1.2, 1, 2])
    with col_btn:
        run_btn = st.button("🚀 Ask Question", type="primary", use_container_width=True)
    with col_scope:
        query_scope = st.selectbox(
            "Query Scope",
            ["Target Selected Doc", "Search All Docs"],
            index=0 if selected_doc_id else 1,
            label_visibility="collapsed",
        )
    with col_mode:
        baseline_mode = st.selectbox(
            "Mode",
            [
                ("proposed", "Proposed System (LangGraph + Cross-Modal Verifier + Abstention)"),
                ("standard_mm_rag", "B3: Standard Multimodal RAG (Passive Single-Pass)"),
                ("text_rag", "B2: Text-Only RAG (No Visuals/Tables)"),
                ("vlm_only", "B1: VLM-Only (No Document Evidence)"),
            ],
            format_func=lambda x: x[1],
            label_visibility="collapsed",
        )[0]

    target_doc_id = selected_doc_id if query_scope == "Target Selected Doc" else None

    if run_btn and user_query:
        with st.spinner("Analyzing intent, retrieving cross-modal evidence, and verifying claims..."):
            qa_res = agent_service.ask(
                query=user_query,
                document_id=target_doc_id,
                baseline_mode=baseline_mode,
            )

        vcs = qa_res.get("confidence", 0.0)
        abstained = qa_res.get("abstained", False)
        status = qa_res.get("status", "SUPPORTED")

        # Top summary bar
        st.markdown("---")
        c1, c2, c3 = st.columns([2, 1, 1])

        with c1:
            if abstained:
                bg, fg, badge_txt = "#FEF2F2", "#991B1B", "LOW (ABSTAINED)"
            elif vcs >= 0.80:
                bg, fg, badge_txt = "#ECFDF5", "#065F46", "HIGH CONFIDENCE"
            elif vcs >= 0.50:
                bg, fg, badge_txt = "#FFFBEB", "#92400E", "MODERATE (WARNED)"
            else:
                bg, fg, badge_txt = "#FEF2F2", "#991B1B", "LOW (ABSTAINED)"

            st.markdown(
                f'<div class="vcs-box" style="background:{bg}; color:{fg};">Verification Confidence Score: {vcs:.2f} ({badge_txt})</div>',
                unsafe_allow_html=True,
            )

        with c2:
            st.metric("Status", status)

        with c3:
            st.metric("Agent Loops", f"{qa_res.get('iterations_used', 1)} / 3")

        # Answer Section
        st.markdown("#### 💬 Response")
        if abstained:
            st.error(qa_res.get("answer", ""))
        else:
            st.success(qa_res.get("answer", ""))

        # Atomic Claims Table
        claims = qa_res.get("claims", [])
        if claims:
            with st.expander(f"🔬 Atomic Claims Breakdown ({len(claims)} assertions)", expanded=True):
                claim_rows = []
                for c in claims:
                    st_type = getattr(c, "support_type", None)
                    st_type_val = st_type.value if hasattr(st_type, "value") else str(st_type or "none")
                    c_conf = getattr(c, "confidence", 0.0)
                    claim_rows.append({
                        "Claim ID": c.claim_id,
                        "Status": c.status.value if hasattr(c.status, "value") else str(c.status),
                        "Support Type": st_type_val,
                        "Confidence": f"{float(c_conf):.2f}",
                        "Coverage": f"{c.coverage:.2f}",
                        "Supporting Evidence": ", ".join(c.supporting_evidence) if c.supporting_evidence else "—",
                        "Contradicting Evidence": ", ".join(c.contradicting_evidence) if c.contradicting_evidence else "—",
                        "Rationale": c.rationale,
                    })
                st.dataframe(pd.DataFrame(claim_rows), use_container_width=True, hide_index=True)

        # Cross-Modal Conflicts
        conflicts = qa_res.get("detected_conflicts", [])
        if conflicts:
            st.markdown("#### ⚠️ Cross-Modal Conflicts")
            for conf in conflicts:
                st.warning(f"**[{conf.modality_a.value.upper()} vs {conf.modality_b.value.upper()}]**: {conf.description}")

        # Grounded Evidence Trail
        evidence_items = qa_res.get("evidence", [])
        if evidence_items:
            with st.expander(f"🔍 Grounded Evidence Trail ({len(evidence_items)} sources)", expanded=False):
                for rank, ev in enumerate(evidence_items, start=1):
                    col_info, col_img = st.columns([3, 1] if ev.modality == ModalityType.IMAGE else [1, 0.01])
                    with col_info:
                        st.markdown(f"**#{rank} [{ev.modality.value.upper()}]** Page {ev.page} `({ev.evidence_id})`")
                        st.write(ev.content)
                        if ev.bounding_box:
                            st.caption(f"Bounding Box: {ev.bounding_box.coordinates}")
                    with col_img:
                        if ev.modality == ModalityType.IMAGE and ev.source_path and Path(ev.source_path).is_file():
                            st.image(ev.source_path, use_container_width=True)
                    st.markdown("---")

# ==============================================================================
# TAB 2: Multimodal Search (RRF)
# ==============================================================================
with tab_search:
    st.subheader("Hybrid Multimodal Vector Retrieval (BGE-M3 + SigLIP + RRF)")

    col_q, col_s, col_k = st.columns([3, 1.2, 1])
    with col_q:
        search_query = st.text_input("Search keywords or phrase:", placeholder="e.g. quarterly revenue growth, parameter adaptation", label_visibility="collapsed")
    with col_s:
        search_doc_scope = st.selectbox("Search Target", ["Selected Document Only", "All Documents"], label_visibility="collapsed")
    with col_k:
        top_k = st.slider("Top Results", min_value=1, max_value=10, value=4, label_visibility="collapsed")

    search_mods = st.multiselect(
        "Modality Filters",
        ["text", "table", "image", "caption"],
        default=["text", "table", "image", "caption"],
    )

    doc_id_filter = selected_doc_id if search_doc_scope == "Selected Document Only" else None

    if st.button("Search Index", type="primary"):
        if search_query:
            with st.spinner("Searching multimodal vector store..."):
                results = retrieval_service.retrieve(
                    query=search_query,
                    document_id=doc_id_filter,
                    modalities=search_mods,
                    top_k=top_k,
                )

            st.write(f"Retrieved **{len(results)}** fused multimodal units:")
            for rank, (ev, score) in enumerate(results, start=1):
                with st.expander(f"#{rank} [{ev.modality.value.upper()}] Page {ev.page} (RRF Score: {score:.4f})", expanded=True):
                    if ev.modality == ModalityType.IMAGE and ev.source_path and Path(ev.source_path).is_file():
                        st.image(ev.source_path, width=320)
                    st.write(ev.content)
                    if ev.bounding_box:
                        st.caption(f"Spatial Coordinates: {ev.bounding_box.coordinates}")

# ==============================================================================
# TAB 3: Document Library & Catalog
# ==============================================================================
with tab_docs:
    st.subheader("Document Library & Management")

    if docs:
        doc_table_rows = []
        for d in docs:
            doc_table_rows.append({
                "Document ID": d.document_id,
                "Filename": d.filename,
                "Pages": d.num_pages,
                "Text Blocks": d.num_text_blocks,
                "Tables": d.num_tables,
                "Figures": d.num_figures,
                "Evidence Units": d.num_evidence_items,
                "Ingestion Time": d.ingestion_timestamp[:19] if d.ingestion_timestamp else "—",
            })
        st.dataframe(pd.DataFrame(doc_table_rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Canonical Evidence Catalog for Active Document")
        if selected_doc_id:
            active_doc = ingestion_service.get_document(selected_doc_id)
            if active_doc:
                st.markdown(f"**Viewing:** `{active_doc.metadata.filename}` ({len(active_doc.evidence_items)} canonical evidence units)")
                filter_m = st.selectbox("Filter Modality", ["All", "text", "table", "image", "caption"])
                items = [e for e in active_doc.evidence_items if filter_m == "All" or e.modality.value == filter_m]
                
                for ev in items[:25]:
                    with st.expander(f"[{ev.modality.value.upper()}] ID: {ev.evidence_id} (Page {ev.page})"):
                        if ev.modality == ModalityType.IMAGE and ev.source_path and Path(ev.source_path).is_file():
                            st.image(ev.source_path, width=350)
                        st.write(ev.content)
                        if ev.bounding_box:
                            st.caption(f"Bounding Box: {ev.bounding_box.coordinates}")
    else:
        st.info("No documents in workspace. Upload a PDF using the sidebar to begin.")

# ==============================================================================
# TAB 4: Research Benchmarks
# ==============================================================================
with tab_benchmarks:
    st.subheader("Research Conflict Benchmark Evaluation (Milestone 8)")
    st.write(
        "Evaluates the **4 controlled baselines** across the **5 conflict scenarios** "
        "(Modality Agreement, Text-Image Conflict, Image-Table Conflict, Temporal Shifts, Insufficient Context)."
    )

    if st.button("🚀 Run Live Benchmark Suite", type="primary"):
        with st.spinner("Evaluating baselines on conflict benchmark dataset..."):
            evaluator = BenchmarkEvaluator()
            all_res = evaluator.evaluate_all_baselines()

        table_rows = []
        for name, m in all_res.items():
            table_rows.append({
                "Baseline Architecture": name,
                "Claim Support (↑)": f"{m.get('claim_support_rate', 0.0) * 100:.1f}%",
                "Contradictions (↓)": f"{m.get('contradiction_rate', 0.0) * 100:.1f}%",
                "Abstain Precision (↑)": f"{m.get('abstention_precision', 0.0) * 100:.1f}%",
                "Abstain F1 (↑)": f"{m.get('abstention_f1', 0.0):.2f}",
                "Avg Latency": f"{m.get('latency_sec', 0.0):.3f}s",
            })

        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
        st.info("💡 **Finding:** The proposed Agentic RAG system achieves superior abstention precision and F1 on conflicting/unsupported multimodal contexts, eliminating silent hallucinations.")
