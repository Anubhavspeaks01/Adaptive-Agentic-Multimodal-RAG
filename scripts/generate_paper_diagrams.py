"""Generate publication-grade SVG and high-resolution PNG diagrams for the research paper:
1. architecture.png (Fig. 1: Proposed system architecture and bounded recovery path)
2. verification.png (Fig. 2: Claim-level verification states and recovery actions)
"""

from pathlib import Path
from playwright.sync_api import sync_playwright

OUTPUT_DIR = Path("/Users/anubhavsingh/Adaptive-Agentic-Multimodal-RAG")
PAPER_FIGURES_DIR = OUTPUT_DIR / "paper_figures"
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

def generate_architecture_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 950" width="1600" height="950" style="background:#ffffff; font-family:'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;">
  <defs>
    <!-- Gradients -->
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#f8fafc"/>
    </linearGradient>
    <linearGradient id="ingestGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#eff6ff"/>
      <stop offset="100%" stop-color="#dbeafe"/>
    </linearGradient>
    <linearGradient id="indexGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ecfdf5"/>
      <stop offset="100%" stop-color="#d1fae5"/>
    </linearGradient>
    <linearGradient id="planGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#f5f3ff"/>
      <stop offset="100%" stop-color="#ede9fe"/>
    </linearGradient>
    <linearGradient id="genGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fffbeb"/>
      <stop offset="100%" stop-color="#fef3c7"/>
    </linearGradient>
    <linearGradient id="verifGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fdf2f8"/>
      <stop offset="100%" stop-color="#fce7f3"/>
    </linearGradient>
    <linearGradient id="diagGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fff1f2"/>
      <stop offset="100%" stop-color="#ffe4e6"/>
    </linearGradient>
    <linearGradient id="abstainGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#f8fafc"/>
      <stop offset="100%" stop-color="#e2e8f0"/>
    </linearGradient>

    <!-- Filters -->
    <filter id="shadow" x="-5%" y="-5%" width="110%" height="115%" filterUnits="userSpaceOnUse">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#0f172a" flood-opacity="0.06"/>
    </filter>
    <filter id="glowGreen" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="2" stdDeviation="4" flood-color="#10b981" flood-opacity="0.3"/>
    </filter>
    <filter id="glowRed" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="2" stdDeviation="4" flood-color="#ef4444" flood-opacity="0.3"/>
    </filter>

    <!-- Markers -->
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
    <marker id="arrowRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>

  <!-- Canvas Background -->
  <rect width="1600" height="950" fill="url(#bgGrad)" />

  <!-- Outer Header -->
  <g transform="translate(50, 35)">
    <text x="0" y="24" font-size="22" font-weight="800" fill="#0f172a" letter-spacing="-0.5px">Adaptive Agentic Multimodal RAG: System Architecture &amp; Bounded Recovery</text>
    <text x="0" y="46" font-size="13" font-weight="500" fill="#64748b">Cross-Modal Document Decomposition, RRF Hybrid Retrieval, Claim Verification &amp; Selective Abstention</text>
  </g>

  <!-- ======================================================== -->
  <!-- COLUMN 1: Ingestion & Multimodal Vector Indexing (M1-M2) -->
  <!-- ======================================================== -->
  <!-- Bounding Group: Ingestion & Indexing -->
  <g transform="translate(50, 105)">
    <rect width="330" height="770" rx="16" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow)"/>
    <rect width="330" height="42" rx="16" fill="#f1f5f9"/>
    <rect y="26" width="330" height="16" fill="#f1f5f9"/>
    <text x="20" y="27" font-size="13" font-weight="700" fill="#334155" letter-spacing="0.5px">1. MULTIMODAL INGESTION &amp; INDEX</text>

    <!-- Sub-Box 1: Raw Document Ingestion -->
    <g transform="translate(20, 60)">
      <rect width="290" height="110" rx="10" fill="url(#ingestGrad)" stroke="#93c5fd" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#1e40af">Milestone 1: PDF Decomposition</text>
      <text x="16" y="44" font-size="11" font-weight="600" fill="#3b82f6">• PyMuPDF Spatial Layout Analysis</text>
      <text x="16" y="62" font-size="11" fill="#475569">• Structure: Paragraphs, Tables, Figures</text>
      <text x="16" y="80" font-size="11" fill="#475569">• Bounding Boxes [x₀, y₀, x₁, y₁] &amp; Pages</text>
      <text x="16" y="98" font-size="10.5" font-weight="600" fill="#1e3a8a">Canonical Evidence Schema</text>
    </g>

    <!-- Flow Arrow down -->
    <path d="M 165 170 L 165 200" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- Sub-Box 2: Canonical Chunks -->
    <g transform="translate(20, 205)">
      <rect width="290" height="145" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>
      <text x="16" y="24" font-size="12" font-weight="700" fill="#0f172a">Canonical Evidence Modal Streams</text>
      
      <!-- Text / Caption Chunk -->
      <rect x="14" y="36" width="262" height="28" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
      <text x="24" y="54" font-size="11" font-weight="600" fill="#334155">📄 Text &amp; Section Chunks (1024-d)</text>

      <!-- Table Chunk -->
      <rect x="14" y="72" width="262" height="28" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
      <text x="24" y="90" font-size="11" font-weight="600" fill="#0369a1">📊 Extracted Tables (Markdown/CSV)</text>

      <!-- Figure Chunk -->
      <rect x="14" y="108" width="262" height="28" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>
      <text x="24" y="126" font-size="11" font-weight="600" fill="#7c3aed">🖼️ Extracted Figures &amp; Captions</text>
    </g>

    <!-- Flow Arrow down -->
    <path d="M 165 350 L 165 380" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- Sub-Box 3: Embedders & Vector Store -->
    <g transform="translate(20, 385)">
      <rect width="290" height="180" rx="10" fill="url(#indexGrad)" stroke="#a7f3d0" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#065f46">Milestone 2: Hybrid Multimodal Index</text>
      <text x="16" y="46" font-size="11" font-weight="600" fill="#047857">Dual Multimodal Embedders:</text>
      <text x="26" y="66" font-size="11" fill="#334155">• <b>BGE-M3:</b> Dense &amp; Lexical BM25</text>
      <text x="26" y="84" font-size="11" fill="#334155">• <b>SigLIP:</b> 768-d Visual Embeddings</text>
      
      <rect x="14" y="98" width="262" height="70" rx="8" fill="#ffffff" stroke="#6ee7b7"/>
      <text x="24" y="118" font-size="11" font-weight="700" fill="#065f46">Hybrid Storage Engine</text>
      <text x="24" y="136" font-size="10.5" fill="#475569">• FAISS L2/Cosine Multimodal Store</text>
      <text x="24" y="152" font-size="10.5" fill="#475569">• Qdrant Modality Payload Filtering</text>
    </g>

    <!-- Sub-Box 4: Document Metadata Store -->
    <g transform="translate(20, 580)">
      <rect width="290" height="165" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>
      <text x="16" y="24" font-size="12" font-weight="700" fill="#334155">Multi-Document Workspace</text>
      <text x="16" y="44" font-size="11" fill="#64748b">• Document-level metadata catalogs</text>
      <text x="16" y="62" font-size="11" fill="#64748b">• Spatial bounding box coordinates</text>
      <text x="16" y="80" font-size="11" fill="#64748b">• Full persistence: .faiss + metadata.json</text>
      
      <rect x="14" y="96" width="262" height="54" rx="6" fill="#eff6ff" stroke="#bfdbfe"/>
      <text x="24" y="116" font-size="11" font-weight="700" fill="#1e40af">⚡ Document Context Scope</text>
      <text x="24" y="134" font-size="10.5" fill="#1d4ed8">Isolated retrieval per targeted PDF</text>
    </g>
  </g>

  <!-- ======================================================== -->
  <!-- COLUMN 2: Query Planning, Routing & RRF Retrieval        -->
  <!-- ======================================================== -->
  <g transform="translate(410, 105)">
    <rect width="360" height="770" rx="16" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow)"/>
    <rect width="360" height="42" rx="16" fill="#f1f5f9"/>
    <rect y="26" width="360" height="16" fill="#f1f5f9"/>
    <text x="20" y="27" font-size="13" font-weight="700" fill="#334155" letter-spacing="0.5px">2. QUERY PLANNING &amp; HYBRID RRF</text>

    <!-- User Query Input -->
    <g transform="translate(20, 60)">
      <rect width="320" height="70" rx="10" fill="#f8fafc" stroke="#3b82f6" stroke-width="1.5"/>
      <text x="16" y="24" font-size="12" font-weight="700" fill="#1e40af">User Multimodal Query Q</text>
      <text x="16" y="44" font-size="11" font-style="italic" fill="#475569">"Compare Table 1 efficiency with Figure 2"</text>
      <rect x="235" y="10" width="70" height="20" rx="10" fill="#dbeafe"/>
      <text x="246" y="24" font-size="10" font-weight="700" fill="#1d4ed8">Input Q</text>
    </g>

    <!-- Arrow down -->
    <path d="M 180 130 L 180 160" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- Query Planner & Router (M3) -->
    <g transform="translate(20, 165)">
      <rect width="320" height="180" rx="10" fill="url(#planGrad)" stroke="#c4b5fd" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#5b21b6">Milestone 3: Query Intent Planner</text>
      <text x="16" y="46" font-size="11" font-weight="600" fill="#6d28d9">Intent Classification:</text>
      <text x="24" y="66" font-size="11" fill="#475569">• cross_modal_comparison</text>
      <text x="24" y="84" font-size="11" fill="#475569">• tabular_metric_lookup / visual_spatial</text>

      <rect x="14" y="98" width="292" height="70" rx="8" fill="#ffffff" stroke="#ddd6fe"/>
      <text x="24" y="118" font-size="11" font-weight="700" fill="#5b21b6">Modality Constraint Router</text>
      <text x="24" y="136" font-size="10.5" fill="#475569">• q_tab: Table &amp; metric sub-query</text>
      <text x="24" y="152" font-size="10.5" fill="#475569">• q_fig: Figure &amp; caption visual sub-query</text>
    </g>

    <!-- Arrow down -->
    <path d="M 180 345 L 180 375" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- RRF Fusion Engine (M2/M4) -->
    <g transform="translate(20, 380)">
      <rect width="320" height="195" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#0f172a">Reciprocal Rank Fusion (RRF)</text>
      <text x="16" y="44" font-size="11" fill="#64748b">Unified rank merging across modalities:</text>

      <!-- Formula Box -->
      <rect x="14" y="56" width="292" height="48" rx="8" fill="#f8fafc" stroke="#94a3b8" stroke-dasharray="3,3"/>
      <text x="32" y="85" font-family="'Times New Roman', serif" font-size="13" font-weight="bold" fill="#0f172a">RRF(d) = ∑_{m ∈ M} 1 / (60 + r_m(d))</text>

      <text x="16" y="126" font-size="11" fill="#334155">• Parallel searches: BM25 + BGE-M3 + SigLIP</text>
      <text x="16" y="144" font-size="11" fill="#334155">• Modality weighting: α_tab = 1.2, α_fig = 1.1</text>
      <text x="16" y="162" font-size="11" font-weight="600" fill="#059669">Output: Top-K Grounded Multimodal Evidence E</text>
    </g>

    <!-- Arrow down -->
    <path d="M 180 575 L 180 605" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- Grounded Candidate Generation (M4) -->
    <g transform="translate(20, 610)">
      <rect width="320" height="145" rx="10" fill="url(#genGrad)" stroke="#fcd34d" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#92400e">Milestone 4: Candidate Generation</text>
      <text x="16" y="44" font-size="11" fill="#78350f">• Grounded Vision-Language Model (VLM)</text>
      <text x="16" y="62" font-size="11" fill="#78350f">• Conditioned strictly on Evidence E</text>
      <text x="16" y="80" font-size="11" fill="#78350f">• Strict spatial citations: [p. 4, tab_1], [p. 2, fig_2]</text>

      <rect x="14" y="94" width="292" height="40" rx="6" fill="#ffffff" stroke="#fde68a"/>
      <text x="24" y="118" font-size="11" font-weight="700" fill="#b45309">Draft Candidate Answer A_cand</text>
    </g>
  </g>

  <!-- Connection: Col 1 FAISS -> Col 2 RRF Search -->
  <path d="M 380 480 C 395 480, 400 480, 410 480" stroke="#059669" stroke-width="2" marker-end="url(#arrowGreen)"/>

  <!-- Connection: Col 2 Candidate Gen -> Col 3 Claim Decomposer -->
  <path d="M 770 680 C 800 680, 810 200, 840 200" stroke="#2563eb" stroke-width="2" fill="none" marker-end="url(#arrowBlue)"/>

  <!-- ======================================================== -->
  <!-- COLUMN 3: Verification Engine & Bounded Recovery (M5-M8) -->
  <!-- ======================================================== -->
  <g transform="translate(840, 105)">
    <rect width="350" height="770" rx="16" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow)"/>
    <rect width="350" height="42" rx="16" fill="#f1f5f9"/>
    <rect y="26" width="350" height="16" fill="#f1f5f9"/>
    <text x="20" y="27" font-size="13" font-weight="700" fill="#334155" letter-spacing="0.5px">3. CLAIM VERIFICATION ENGINE</text>

    <!-- Atomic Claim Decomposition (M5) -->
    <g transform="translate(20, 60)">
      <rect width="310" height="120" rx="10" fill="url(#planGrad)" stroke="#c4b5fd" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#5b21b6">Milestone 5: Claim Decomposition</text>
      <text x="16" y="44" font-size="11" fill="#475569">Deconstructs A_cand into Atomic Propositions:</text>
      <text x="16" y="64" font-size="11" font-weight="600" fill="#334155">• c₁: LoRA trainable parameters = 0.01%</text>
      <text x="16" y="82" font-size="11" font-weight="600" fill="#334155">• c₂: Rank r=4 reduces GPU memory by 3x</text>
      <text x="16" y="100" font-size="11" font-weight="600" fill="#334155">• c₃: Direct metric comparison ($64M vs $41M)</text>
    </g>

    <!-- Arrow down -->
    <path d="M 175 180 L 175 210" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- Cross-Modal Evidence Verifier (M6) -->
    <g transform="translate(20, 215)">
      <rect width="310" height="240" rx="10" fill="url(#verifGrad)" stroke="#f472b6" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#831843">Milestone 6: Cross-Modal Verifier</text>
      <text x="16" y="44" font-size="11" fill="#701a75">Validates each claim against evidence chunks:</text>

      <!-- Status badges -->
      <g transform="translate(14, 56)">
        <rect width="130" height="32" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>
        <text x="10" y="20" font-size="10.5" font-weight="700" fill="#065f46">✔ SUPPORTED</text>

        <rect x="145" width="135" height="32" rx="6" fill="#fef2f2" stroke="#fca5a5"/>
        <text x="155" y="20" font-size="10.5" font-weight="700" fill="#991b1b">✘ CONTRADICTED</text>
      </g>
      <g transform="translate(14, 96)">
        <rect width="130" height="32" rx="6" fill="#fffbeb" stroke="#fde68a"/>
        <text x="10" y="20" font-size="10.5" font-weight="700" fill="#92400e">⚠️ INSUFFICIENT</text>

        <rect x="145" width="135" height="32" rx="6" fill="#f1f5f9" stroke="#cbd5e1"/>
        <text x="155" y="20" font-size="10.5" font-weight="700" fill="#475569">○ UNSUPPORTED</text>
      </g>

      <!-- Conflict Detector Box -->
      <rect x="14" y="138" width="280" height="88" rx="8" fill="#ffffff" stroke="#ec4899"/>
      <text x="24" y="158" font-size="11" font-weight="700" fill="#831843">Cross-Modal Conflict Detector</text>
      <text x="24" y="176" font-size="10.5" fill="#475569">• Compares Text vs Table numerical metrics</text>
      <text x="24" y="192" font-size="10.5" fill="#475569">• Compares Table values vs Figure trends</text>
      <text x="24" y="208" font-size="10.5" font-weight="600" fill="#dc2626">• Flags factual discrepancy events</text>
    </g>

    <!-- Arrow down to Decision Diamond -->
    <path d="M 175 455 L 175 490" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- LangGraph Routing Decision Diamond -->
    <g transform="translate(85, 495)">
      <polygon points="90,0 180,45 90,90 0,45" fill="#f8fafc" stroke="#3b82f6" stroke-width="2"/>
      <text x="90" y="38" font-size="11" font-weight="700" fill="#1e40af" text-anchor="middle">Contradictions /</text>
      <text x="90" y="52" font-size="11" font-weight="700" fill="#1e40af" text-anchor="middle">Insufficiencies?</text>
    </g>

    <!-- Branch: Iteration Limit Check (k < 3) -->
    <text x="140" y="605" font-size="11" font-weight="700" fill="#dc2626">Yes (k &lt; 3)</text>
    <path d="M 175 585 L 175 625" stroke="#dc2626" stroke-width="2" marker-end="url(#arrowRed)"/>

    <!-- Failure Diagnostician & Re-Retrieval (M7) -->
    <g transform="translate(20, 630)">
      <rect width="310" height="125" rx="10" fill="url(#diagGrad)" stroke="#fda4af" stroke-width="1.2"/>
      <text x="16" y="24" font-size="12.5" font-weight="700" fill="#9f1239">Milestone 7: Agent Diagnostician</text>
      <text x="16" y="44" font-size="11" fill="#881337">• Diagnoses root-cause failure pattern</text>
      <text x="16" y="62" font-size="11" fill="#881337">• Reformulates expanded sub-queries</text>
      <text x="16" y="80" font-size="11" fill="#881337">• Reroutes missing modalities &amp; budget</text>
      <text x="16" y="102" font-size="11" font-weight="700" fill="#b91c1c">Bounded Loop: k = k + 1 (Max 3 loops)</text>
    </g>
  </g>

  <!-- Bounded Recovery Loop Back to Retrieval/Generation -->
  <path d="M 840 690 C 790 690, 790 420, 750 420" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="6,4" fill="none" marker-end="url(#arrowRed)"/>
  <rect x="755" y="475" width="90" height="26" rx="6" fill="#fee2e2" stroke="#f87171"/>
  <text x="762" y="492" font-size="10.5" font-weight="700" fill="#991b1b">Re-Retrieval</text>

  <!-- ======================================================== -->
  <!-- COLUMN 4: Decision, VCS Scoring & Selective Abstention   -->
  <!-- ======================================================== -->
  <g transform="translate(1230, 105)">
    <rect width="320" height="770" rx="16" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow)"/>
    <rect width="320" height="42" rx="16" fill="#f1f5f9"/>
    <rect y="26" width="320" height="16" fill="#f1f5f9"/>
    <text x="20" y="27" font-size="13" font-weight="700" fill="#334155" letter-spacing="0.5px">4. SCORING &amp; DECISION (M8)</text>

    <!-- Branch from Diamond: All Supported or k=3 -->
    <!-- Connection from Diamond Right to Column 4 -->
    <path d="M 1020 540 C 1120 540, 1150 180, 1230 180" stroke="#059669" stroke-width="2" fill="none" marker-end="url(#arrowGreen)"/>
    <text x="1040" y="525" font-size="11" font-weight="700" fill="#059669">No / k = 3</text>

    <!-- VCS Scoring Box -->
    <g transform="translate(20, 60)">
      <rect width="280" height="200" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
      <text x="16" y="24" font-size="13" font-weight="700" fill="#0f172a">Evidence Scorer: VCS Metric</text>
      <text x="16" y="44" font-size="11" fill="#64748b">Verification Confidence Score formula:</text>

      <rect x="12" y="56" width="256" height="58" rx="8" fill="#ffffff" stroke="#94a3b8" stroke-dasharray="3,3"/>
      <text x="20" y="78" font-family="'Times New Roman', serif" font-size="11.5" font-weight="bold" fill="#0f172a">VCS = w_s·S_ratio - w_c·C_ratio</text>
      <text x="56" y="98" font-family="'Times New Roman', serif" font-size="11.5" font-weight="bold" fill="#0f172a">+ w_cov·Cov + w_r·R_score</text>

      <text x="16" y="134" font-size="11" fill="#334155">• w_s = 0.35, w_c = 0.45 (Heavy conflict penalty)</text>
      <text x="16" y="152" font-size="11" fill="#334155">• w_cov = 0.10, w_r = 0.10</text>
      <text x="16" y="172" font-size="11" font-weight="600" fill="#2563eb">Continuous Range: VCS ∈ [0.0, 1.0]</text>
    </g>

    <!-- Arrow down -->
    <path d="M 160 260 L 160 295" stroke="#94a3b8" stroke-width="2" marker-end="url(#arrow)"/>

    <!-- Abstention Threshold Splitter -->
    <g transform="translate(20, 300)">
      <rect width="280" height="70" rx="8" fill="#f1f5f9" stroke="#94a3b8"/>
      <text x="140" y="28" font-size="12" font-weight="700" fill="#1e293b" text-anchor="middle">Abstention Threshold Check</text>
      <text x="140" y="48" font-size="12" font-weight="bold" fill="#3b82f6" text-anchor="middle">Is VCS ≥ 0.50 and |Conflicts| = 0 ?</text>
    </g>

    <!-- Split Branches -->
    <path d="M 90 370 L 90 410" stroke="#059669" stroke-width="2" marker-end="url(#arrowGreen)"/>
    <text x="40" y="395" font-size="11" font-weight="700" fill="#059669">YES (Pass)</text>

    <path d="M 230 370 L 230 550" stroke="#dc2626" stroke-width="2" marker-end="url(#arrowRed)"/>
    <text x="240" y="395" font-size="11" font-weight="700" fill="#dc2626">NO (Fail)</text>

    <!-- Output 1: Grounded Answer -->
    <g transform="translate(15, 415)">
      <rect width="180" height="110" rx="10" fill="#ecfdf5" stroke="#10b981" stroke-width="2" filter="url(#glowGreen)"/>
      <text x="14" y="24" font-size="12" font-weight="800" fill="#065f46">✔ GROUNDED ANSWER</text>
      <text x="14" y="44" font-size="10.5" fill="#047857">• Verified atomic claims</text>
      <text x="14" y="62" font-size="10.5" fill="#047857">• Cross-modal citations</text>
      <text x="14" y="80" font-size="10.5" fill="#047857">• Bounding box coordinates</text>
      <text x="14" y="98" font-size="10.5" font-weight="700" fill="#065f46">VCS ≥ 0.80: High Conf.</text>
    </g>

    <!-- Output 2: Selective Abstention -->
    <g transform="translate(15, 555)">
      <rect width="280" height="195" rx="10" fill="#fef2f2" stroke="#ef4444" stroke-width="2" filter="url(#glowRed)"/>
      <text x="14" y="26" font-size="12.5" font-weight="800" fill="#991b1b">⚠️ SELECTIVE ABSTENTION</text>
      <text x="14" y="48" font-size="11" font-weight="700" fill="#b91c1c">Explicit Hallucination Refusal:</text>
      <text x="14" y="70" font-size="10.5" fill="#7f1d1d">"I am unable to answer with sufficient</text>
      <text x="14" y="86" font-size="10.5" fill="#7f1d1d">confidence based on the provided document."</text>
      
      <rect x="12" y="100" width="256" height="82" rx="6" fill="#ffffff" stroke="#fca5a5"/>
      <text x="20" y="120" font-size="10.5" font-weight="700" fill="#991b1b">Structured Conflict Audit:</text>
      <text x="20" y="138" font-size="10" fill="#475569">• Disagreement: Table 1 vs Figure 2</text>
      <text x="20" y="154" font-size="10" fill="#475569">• Contradicted Claim: claim_3</text>
      <text x="20" y="170" font-size="10" font-weight="600" fill="#dc2626">• Zero Hallucination Guarantee</text>
    </g>
  </g>

  <!-- Global Footer Caption -->
  <text x="800" y="920" font-size="13" font-style="italic" fill="#64748b" text-anchor="middle">Fig. 1. Proposed system architecture: layout-aware multimodal ingestion, hybrid RRF retrieval, atomic claim verification, and bounded LangGraph recovery path.</text>
</svg>
"""

def generate_verification_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 950" width="1600" height="950" style="background:#ffffff; font-family:'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;">
  <defs>
    <!-- Gradients -->
    <linearGradient id="bgGrad2" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#f8fafc"/>
    </linearGradient>
    <linearGradient id="supGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#ecfdf5"/>
      <stop offset="100%" stop-color="#a7f3d0"/>
    </linearGradient>
    <linearGradient id="contraGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fef2f2"/>
      <stop offset="100%" stop-color="#fecaca"/>
    </linearGradient>
    <linearGradient id="insuffGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fffbeb"/>
      <stop offset="100%" stop-color="#fde68a"/>
    </linearGradient>

    <!-- Filters -->
    <filter id="shadow2" x="-5%" y="-5%" width="110%" height="115%" filterUnits="userSpaceOnUse">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#0f172a" flood-opacity="0.07"/>
    </filter>

    <!-- Markers -->
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
  </defs>

  <!-- Background -->
  <rect width="1600" height="950" fill="url(#bgGrad2)"/>

  <!-- Title & Subtitle -->
  <g transform="translate(50, 35)">
    <text x="0" y="24" font-size="22" font-weight="800" fill="#0f172a" letter-spacing="-0.5px">Claim-Level Verification State Machine &amp; Dynamic Recovery Actions</text>
    <text x="0" y="46" font-size="13" font-weight="500" fill="#64748b">Cross-Modal Verification Rules, Conflict Detection, Failure Diagnostics, and Bounded Recovery Execution</text>
  </g>

  <!-- ======================================================== -->
  <!-- LEFT SECTION: Inputs & Claim-Level States                -->
  <!-- ======================================================== -->
  <!-- Candidate Answer Decomposition -->
  <g transform="translate(50, 100)">
    <rect width="320" height="230" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow2)"/>
    <rect width="320" height="38" rx="14" fill="#f1f5f9"/>
    <rect y="24" width="320" height="14" fill="#f1f5f9"/>
    <text x="18" y="25" font-size="12" font-weight="700" fill="#334155">1. ATOMIC CLAIM INPUTS (c_i ∈ C)</text>

    <!-- Claim items -->
    <g transform="translate(15, 52)">
      <rect width="290" height="48" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>
      <text x="12" y="20" font-size="11" font-weight="700" fill="#0f172a">Claim c₁ [Textual Metric]:</text>
      <text x="12" y="38" font-size="10.5" fill="#475569">"Trainable parameters are reduced by 10,000x"</text>
    </g>
    <g transform="translate(15, 108)">
      <rect width="290" height="48" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>
      <text x="12" y="20" font-size="11" font-weight="700" fill="#0f172a">Claim c₂ [Tabular Metric]:</text>
      <text x="12" y="38" font-size="10.5" fill="#475569">"Table 1 shows WikiSQL execution accuracy of 86.2%"</text>
    </g>
    <g transform="translate(15, 164)">
      <rect width="290" height="52" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>
      <text x="12" y="20" font-size="11" font-weight="700" fill="#0f172a">Claim c₃ [Cross-Modal Comparison]:</text>
      <text x="12" y="36" font-size="10" fill="#475569">"Figure 2 architecture reflects efficiency in Table 1"</text>
    </g>
  </g>

  <!-- Retrieved Multimodal Evidence Units -->
  <g transform="translate(50, 355)">
    <rect width="320" height="230" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow2)"/>
    <rect width="320" height="38" rx="14" fill="#f1f5f9"/>
    <rect y="24" width="320" height="14" fill="#f1f5f9"/>
    <text x="18" y="25" font-size="12" font-weight="700" fill="#334155">2. MULTIMODAL EVIDENCE POOL (E)</text>

    <!-- Evidence items -->
    <g transform="translate(15, 52)">
      <rect width="290" height="48" rx="8" fill="#eff6ff" stroke="#bfdbfe"/>
      <text x="12" y="20" font-size="11" font-weight="700" fill="#1e40af">E_text [Page 3]: Text Section</text>
      <text x="12" y="38" font-size="10.5" fill="#334155">"We reduce storage requirements by 3 orders of magnitude"</text>
    </g>
    <g transform="translate(15, 108)">
      <rect width="290" height="48" rx="8" fill="#ecfdf5" stroke="#a7f3d0"/>
      <text x="12" y="20" font-size="11" font-weight="700" fill="#065f46">E_table [Page 4]: Table 1</text>
      <text x="12" y="38" font-size="10.5" fill="#334155">"LoRA parameters: 41M vs Full Fine-Tuning: 64M"</text>
    </g>
    <g transform="translate(15, 164)">
      <rect width="290" height="52" rx="8" fill="#f5f3ff" stroke="#ddd6fe"/>
      <text x="12" y="20" font-size="11" font-weight="700" fill="#6d28d9">E_fig [Page 2]: Figure 2 &amp; Caption</text>
      <text x="12" y="36" font-size="10" fill="#334155">"Linear rank decomposition ΔW = B · A, r &lt;&lt; d"</text>
    </g>
  </g>

  <!-- Connect inputs to central engine -->
  <path d="M 370 215 C 400 215, 400 340, 420 340" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
  <path d="M 370 470 C 400 470, 400 360, 420 360" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

  <!-- ======================================================== -->
  <!-- CENTER SECTION: Verification States & Rules Engine        -->
  <!-- ======================================================== -->
  <g transform="translate(420, 100)">
    <rect width="450" height="770" rx="16" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow2)"/>
    <rect width="450" height="42" rx="16" fill="#f1f5f9"/>
    <rect y="26" width="450" height="16" fill="#f1f5f9"/>
    <text x="20" y="27" font-size="13" font-weight="700" fill="#334155">3. CROSS-MODAL VERIFICATION STATES</text>

    <!-- State 1: SUPPORTED -->
    <g transform="translate(20, 60)">
      <rect width="410" height="150" rx="12" fill="url(#supGrad)" stroke="#10b981" stroke-width="1.5"/>
      <text x="20" y="26" font-size="14" font-weight="800" fill="#065f46">STATE 1: SUPPORTED (c_i ∈ S)</text>
      <text x="20" y="48" font-size="11.5" font-weight="600" fill="#047857">Condition: Entailment &amp; Parameter Match</text>
      <text x="20" y="68" font-size="11" fill="#334155">• Claim proposition is directly substantiated by E_m</text>
      <text x="20" y="86" font-size="11" fill="#334155">• Coverage ratio Cov(c_i) ≥ 0.80</text>
      <text x="20" y="104" font-size="11" fill="#334155">• No conflicting cross-modal claims detected</text>
      
      <rect x="20" y="114" width="370" height="26" rx="6" fill="#ffffff" stroke="#6ee7b7"/>
      <text x="30" y="132" font-size="11" font-weight="700" fill="#065f46">Action: Append Evidence ID, +w_s to VCS Score</text>
    </g>

    <!-- State 2: CONTRADICTED -->
    <g transform="translate(20, 225)">
      <rect width="410" height="165" rx="12" fill="url(#contraGrad)" stroke="#ef4444" stroke-width="1.5"/>
      <text x="20" y="26" font-size="14" font-weight="800" fill="#991b1b">STATE 2: CONTRADICTED (c_i ∈ X)</text>
      <text x="20" y="48" font-size="11.5" font-weight="600" fill="#b91c1c">Condition: Factual Inconsistency / Modality Disagreement</text>
      <text x="20" y="68" font-size="11" fill="#7f1d1d">• Numerical mismatch: Text value ≠ Table value</text>
      <text x="20" y="86" font-size="11" fill="#7f1d1d">• Trend conflict: Table metrics oppose Figure visual slope</text>
      <text x="20" y="104" font-size="11" fill="#7f1d1d">• CrossModalConflict record emitted with evidence IDs</text>

      <rect x="20" y="120" width="370" height="34" rx="6" fill="#ffffff" stroke="#fca5a5"/>
      <text x="30" y="136" font-size="11" font-weight="700" fill="#991b1b">Action: Heavy Penalty -w_c to VCS;</text>
      <text x="30" y="148" font-size="10.5" font-weight="600" fill="#dc2626">Pass conflict to Diagnostician for Targeted Re-Retrieval</text>
    </g>

    <!-- State 3: INSUFFICIENT / UNSUPPORTED -->
    <g transform="translate(20, 405)">
      <rect width="410" height="155" rx="12" fill="url(#insuffGrad)" stroke="#f59e0b" stroke-width="1.5"/>
      <text x="20" y="26" font-size="14" font-weight="800" fill="#92400e">STATE 3: INSUFFICIENT / UNSUPPORTED (c_i ∈ U)</text>
      <text x="20" y="48" font-size="11.5" font-weight="600" fill="#b45309">Condition: Missing Modality / Low Coverage</text>
      <text x="20" y="68" font-size="11" fill="#78350f">• Crucial entity or metric ungrounded in retrieved chunks</text>
      <text x="20" y="86" font-size="11" fill="#78350f">• Parameter coverage Cov(c_i) &lt; 0.50</text>
      <text x="20" y="104" font-size="11" fill="#78350f">• Target modality was unindexed or filtered out</text>

      <rect x="20" y="116" width="370" height="28" rx="6" fill="#ffffff" stroke="#fde68a"/>
      <text x="30" y="134" font-size="11" font-weight="700" fill="#b45309">Action: Trigger Modality Expansion &amp; Broad Search</text>
    </g>

    <!-- Summary Statistics in Verifier -->
    <g transform="translate(20, 580)">
      <rect width="410" height="170" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>
      <text x="18" y="24" font-size="12" font-weight="700" fill="#334155">Aggregate Verification State Vector</text>
      
      <rect x="18" y="38" width="374" height="28" rx="6" fill="#ffffff" stroke="#cbd5e1"/>
      <text x="28" y="56" font-family="'Times New Roman', serif" font-size="12" font-weight="bold" fill="#0f172a">V_state = [ |S|/N, |X|/N, |U|/N, Cov_avg, Conflicts_detected ]</text>

      <text x="18" y="90" font-size="11" fill="#475569">• Evaluated across all N claims simultaneously</text>
      <text x="18" y="108" font-size="11" fill="#475569">• Determines transition route in LangGraph orchestrator</text>
      <text x="18" y="126" font-size="11" font-weight="600" fill="#2563eb">• Bounded loop trigger: |X| &gt; 0 or |U| &gt; 0 and k &lt; 3</text>
    </g>
  </g>

  <!-- ======================================================== -->
  <!-- RIGHT SECTION: Diagnostic & Bounded Recovery Execution  -->
  <!-- ======================================================== -->
  <g transform="translate(910, 100)">
    <rect width="640" height="770" rx="16" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#shadow2)"/>
    <rect width="640" height="42" rx="16" fill="#f1f5f9"/>
    <rect y="26" width="640" height="16" fill="#f1f5f9"/>
    <text x="20" y="27" font-size="13" font-weight="700" fill="#334155">4. AGENTIC FAILURE DIAGNOSTIC &amp; RECOVERY ACTIONS</text>

    <!-- Connect Verifier to Diagnostician -->
    <path d="M 870 300 C 890 300, 890 140, 930 140" stroke="#dc2626" stroke-width="2" marker-end="url(#arrRed)"/>
    <path d="M 870 470 C 890 470, 890 200, 930 200" stroke="#f59e0b" stroke-width="2" marker-end="url(#arr)"/>

    <!-- Failure Diagnostician Card -->
    <g transform="translate(20, 60)">
      <rect width="600" height="175" rx="12" fill="#fff1f2" stroke="#f43f5e" stroke-width="1.5"/>
      <text x="20" y="26" font-size="14" font-weight="800" fill="#9f1239">Agentic Failure Diagnostician (Milestone 7)</text>
      <text x="20" y="48" font-size="11.5" font-weight="600" fill="#be123c">Root-Cause Analysis &amp; Action Synthesis:</text>

      <g transform="translate(20, 60)">
        <rect width="175" height="100" rx="8" fill="#ffffff" stroke="#fecdd3"/>
        <text x="10" y="20" font-size="11" font-weight="700" fill="#9f1239">Pattern A: Value Conflict</text>
        <text x="10" y="38" font-size="10" fill="#475569">• Target: Table vs Text</text>
        <text x="10" y="54" font-size="10" fill="#475569">• Action: Broaden Table search</text>
        <text x="10" y="70" font-size="10" fill="#475569">• Retrieve adjacent columns</text>
        <text x="10" y="88" font-size="10" font-weight="600" fill="#e11d48">Expand numerical context</text>
      </g>

      <g transform="translate(210, 60)">
        <rect width="175" height="100" rx="8" fill="#ffffff" stroke="#fecdd3"/>
        <text x="10" y="20" font-size="11" font-weight="700" fill="#9f1239">Pattern B: Visual Mismatch</text>
        <text x="10" y="38" font-size="10" fill="#475569">• Target: Figure / Chart</text>
        <text x="10" y="54" font-size="10" fill="#475569">• Action: Retrieve SigLIP</text>
        <text x="10" y="70" font-size="10" fill="#475569">• Pull Figure caption chunk</text>
        <text x="10" y="88" font-size="10" font-weight="600" fill="#e11d48">Multi-modal anchor fusion</text>
      </g>

      <g transform="translate(400, 60)">
        <rect width="180" height="100" rx="8" fill="#ffffff" stroke="#fecdd3"/>
        <text x="10" y="20" font-size="11" font-weight="700" fill="#9f1239">Pattern C: Low Coverage</text>
        <text x="10" y="38" font-size="10" fill="#475569">• Target: Missing Entity</text>
        <text x="10" y="54" font-size="10" fill="#475569">• Action: Synonym expansion</text>
        <text x="10" y="70" font-size="10" fill="#475569">• Increase Top-K budget to 8</text>
        <text x="10" y="88" font-size="10" font-weight="600" fill="#e11d48">Expanded query routing</text>
      </g>
    </g>

    <!-- Arrow down to Bounded Loop Controller -->
    <path d="M 320 235 L 320 270" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr)"/>

    <!-- Bounded Iteration Controller Box -->
    <g transform="translate(20, 275)">
      <rect width="600" height="120" rx="12" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
      <text x="20" y="26" font-size="14" font-weight="800" fill="#1e40af">Bounded Iteration Controller (Loop Counter: k ∈ {1, 2, 3})</text>
      
      <g transform="translate(20, 42)">
        <rect width="265" height="65" rx="8" fill="#ffffff" stroke="#93c5fd"/>
        <text x="12" y="22" font-size="11" font-weight="700" fill="#1e40af">Condition: k &lt; 3 and (|X| &gt; 0 or |U| &gt; 0)</text>
        <text x="12" y="40" font-size="10.5" fill="#1d4ed8">✔ ReRetrievalAction dispatched</text>
        <text x="12" y="56" font-size="10.5" font-weight="600" fill="#2563eb">→ Re-retrieve evidence &amp; re-draft answer</text>
      </g>

      <g transform="translate(305, 42)">
        <rect width="275" height="65" rx="8" fill="#ffffff" stroke="#93c5fd"/>
        <text x="12" y="22" font-size="11" font-weight="700" fill="#1e40af">Condition: k ≥ 3 or All Claims Supported</text>
        <text x="12" y="40" font-size="10.5" fill="#1d4ed8">✔ Terminate recovery loop</text>
        <text x="12" y="56" font-size="10.5" font-weight="600" fill="#059669">→ Route to Final VCS Scoring &amp; Decision</text>
      </g>
    </g>

    <!-- Arrow down to Final Decision Policy -->
    <path d="M 320 395 L 320 435" stroke="#94a3b8" stroke-width="2" marker-end="url(#arr)"/>

    <!-- Final Decision Policy (Milestone 8) -->
    <g transform="translate(20, 440)">
      <rect width="600" height="305" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
      <text x="20" y="26" font-size="14" font-weight="800" fill="#0f172a">Final Verdict &amp; Selective Abstention Policy (Milestone 8)</text>

      <!-- Branch 1: High Confidence -->
      <g transform="translate(20, 45)">
        <rect width="560" height="68" rx="8" fill="#ecfdf5" stroke="#10b981" stroke-width="1.2"/>
        <text x="16" y="22" font-size="12" font-weight="800" fill="#065f46">POLICY A: GROUNDED ANSWER (VCS ≥ 0.80, |X| = 0)</text>
        <text x="16" y="40" font-size="10.5" fill="#047857">• All assertions substantiated with high parameter alignment</text>
        <text x="16" y="56" font-size="10.5" fill="#047857">• Returns grounded answer with exact spatial citations: [p. 4, tab_1], [p. 2, fig_2]</text>
      </g>

      <!-- Branch 2: Moderate / Warned -->
      <g transform="translate(20, 122)">
        <rect width="560" height="68" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.2"/>
        <text x="16" y="22" font-size="12" font-weight="800" fill="#92400e">POLICY B: WARNED PARTIAL ANSWER (0.50 ≤ VCS &lt; 0.80, |X| = 0)</text>
        <text x="16" y="40" font-size="10.5" fill="#78350f">• Core claims supported, but secondary propositions have partial evidence coverage</text>
        <text x="16" y="56" font-size="10.5" fill="#78350f">• Emits answer accompanied by structured caution warning</text>
      </g>

      <!-- Branch 3: Selective Abstention -->
      <g transform="translate(20, 200)">
        <rect width="560" height="95" rx="8" fill="#fef2f2" stroke="#ef4444" stroke-width="1.5"/>
        <text x="16" y="24" font-size="12.5" font-weight="800" fill="#991b1b">POLICY C: SELECTIVE ABSTENTION (VCS &lt; 0.50 or |X| &gt; 0)</text>
        <text x="16" y="44" font-size="11" font-weight="700" fill="#b91c1c">Zero-Tolerance Factual Contradiction Refusal:</text>
        <text x="16" y="62" font-size="10.5" fill="#7f1d1d">• Explicit refusal: "Unable to answer with sufficient confidence based on the provided document"</text>
        <text x="16" y="80" font-size="10.5" font-weight="600" fill="#dc2626">• Provides transparent structural audit: Disputed claims, conflicting modalities, and rejected numbers</text>
      </g>
    </g>
  </g>

  <!-- Global Footer Caption -->
  <text x="800" y="920" font-size="13" font-style="italic" fill="#64748b" text-anchor="middle">Fig. 2. Claim-level verification states (Supported, Contradicted, Insufficient), agentic failure diagnostics, and bounded recovery actions.</text>
</svg>
"""

def main():
    arch_svg_path = OUTPUT_DIR / "architecture.svg"
    verif_svg_path = OUTPUT_DIR / "verification.svg"

    print("1. Writing SVG diagram files...")
    arch_svg = generate_architecture_svg()
    with open(arch_svg_path, "w", encoding="utf-8") as f:
        f.write(arch_svg)
    print(f"   Wrote {arch_svg_path}")

    verif_svg = generate_verification_svg()
    with open(verif_svg_path, "w", encoding="utf-8") as f:
        f.write(verif_svg)
    print(f"   Wrote {verif_svg_path}")

    print("2. Converting SVGs to high-DPI publication-grade PNGs using Playwright...")
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME_PATH,
            headless=True,
        )
        # 2x Device Scale for 300+ DPI razor-sharp print quality
        context = browser.new_context(
            viewport={"width": 1600, "height": 950},
            device_scale_factor=2,
        )
        page = context.new_page()

        # Render architecture.png
        page.goto(f"file://{arch_svg_path.resolve()}", wait_until="networkidle")
        arch_png_path = OUTPUT_DIR / "architecture.png"
        page.screenshot(path=str(arch_png_path), full_page=True)
        page.screenshot(path=str(PAPER_FIGURES_DIR / "architecture.png"), full_page=True)
        print(f"   ✔ Rendered {arch_png_path} ({arch_png_path.stat().st_size} bytes)")

        # Render verification.png
        page.goto(f"file://{verif_svg_path.resolve()}", wait_until="networkidle")
        verif_png_path = OUTPUT_DIR / "verification.png"
        page.screenshot(path=str(verif_png_path), full_page=True)
        page.screenshot(path=str(PAPER_FIGURES_DIR / "verification.png"), full_page=True)
        print(f"   ✔ Rendered {verif_png_path} ({verif_png_path.stat().st_size} bytes)")

        browser.close()

    print("🎉 All paper diagrams generated successfully!")

if __name__ == "__main__":
    main()
