"""Unified Document Ingestion Pipeline.

Orchestrates PDF layout parsing (with OCR fallback), hybrid table extraction,
figure rendering, VLM figure/chart structured captioning, and context-aware chunking
into a canonical multimodal evidence catalog.
"""

import argparse
import logging
from pathlib import Path
from typing import Optional
from config.settings import get_settings
from ingestion.chunker import chunk_text_blocks
from ingestion.image_extractor import enrich_figures_with_vlm, extract_pdf_document_figures
from ingestion.metadata import extract_document_metadata
from ingestion.pdf_parser import parse_pdf_document_text
from ingestion.schemas import CanonicalEvidence, ExtractedDocument, ModalityType
from ingestion.table_extractor import extract_pdf_document_tables

logger = logging.getLogger("ingestion.pipeline")


def ingest_pdf(
    pdf_path: str,
    output_dir: Optional[str] = None,
    figures_dir: Optional[str] = None,
    document_id: Optional[str] = None,
    enable_vlm_captioning: Optional[bool] = None,
) -> ExtractedDocument:
    """Run full multimodal ingestion pipeline on a PDF file."""
    settings = get_settings()
    out_dir = Path(output_dir or settings.paths.extracted)
    fig_dir = Path(figures_dir or settings.paths.figures)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF document not found: {pdf_path}")

    # 1. Metadata extraction & Scanned detection
    metadata = extract_document_metadata(str(path), doc_id_override=document_id)
    doc_id = metadata.document_id
    logger.info(f"Ingesting document '{metadata.filename}' (ID: {doc_id}, Pages: {metadata.num_pages})")

    # 2. Text layout & section extraction (with OCR fallback on scanned pages)
    use_ocr = settings.ingestion.enable_ocr or metadata.is_scanned
    text_blocks = parse_pdf_document_text(str(path), enable_ocr=use_ocr)
    logger.info(f"Extracted {len(text_blocks)} layout text blocks across {metadata.num_pages} pages")

    # 3. Table extraction (PyMuPDF + pdfplumber fallback)
    tables = extract_pdf_document_tables(str(path), strategy=settings.ingestion.table_strategy)
    logger.info(f"Extracted {len(tables)} tables")

    # 4. Figure & Chart extraction with caption linking + optional Gemini VLM transcription
    figures = extract_pdf_document_figures(
        pdf_path=str(path),
        document_id=doc_id,
        output_dir=str(fig_dir),
        min_width=settings.ingestion.min_image_width,
        min_height=settings.ingestion.min_image_height,
        render_dpi=settings.ingestion.render_dpi,
    )
    do_vlm_cap = (
        settings.ingestion.enable_vlm_figure_captioning
        if enable_vlm_captioning is None
        else enable_vlm_captioning
    )
    if do_vlm_cap and figures:
        figures = enrich_figures_with_vlm(figures)
    logger.info(f"Extracted {len(figures)} figures/charts")

    # 5. Context-aware text chunking
    chunks = chunk_text_blocks(
        blocks=text_blocks,
        document_id=doc_id,
        max_words=settings.ingestion.max_chunk_size,
        overlap_words=settings.ingestion.chunk_overlap,
    )
    logger.info(f"Generated {len(chunks)} traceable text chunks")

    # 6. Canonical Evidence transformation
    evidence_items: list[CanonicalEvidence] = []

    # A. Text Chunks as Evidence
    for chunk in chunks:
        evidence_items.append(
            CanonicalEvidence(
                evidence_id=chunk.chunk_id,
                document_id=doc_id,
                modality=ModalityType.TEXT,
                page=chunk.page,
                section=chunk.section,
                content=chunk.text,
                bounding_box=chunk.bounding_box,
                source_path=str(path),
                metadata={
                    "type": "text_chunk",
                    "word_count": chunk.word_count,
                    "constituent_blocks": chunk.constituent_block_ids,
                },
            )
        )

    # B. Tables as Evidence
    for table in tables:
        evidence_items.append(
            CanonicalEvidence(
                evidence_id=f"{doc_id}_{table.table_id}",
                document_id=doc_id,
                modality=ModalityType.TABLE,
                page=table.page,
                section=None,
                content=table.markdown,
                caption=table.caption,
                table_id=table.table_id,
                bounding_box=table.bounding_box,
                source_path=str(path),
                metadata={
                    "headers": table.headers,
                    "num_rows": table.num_rows,
                    "num_cols": table.num_cols,
                    "raw_csv": table.raw_csv,
                },
            )
        )

    # C. Figures as Evidence
    for figure in figures:
        desc_parts = []
        if figure.caption:
            desc_parts.append(figure.caption)
        if figure.vlm_description:
            desc_parts.append(f"Visual Analysis: {figure.vlm_description}")
        content_desc = "\n".join(desc_parts) if desc_parts else f"Visual figure/chart on page {figure.page}."

        evidence_items.append(
            CanonicalEvidence(
                evidence_id=figure.figure_id,
                document_id=doc_id,
                modality=ModalityType.IMAGE,
                page=figure.page,
                section=None,
                content=content_desc,
                caption=figure.caption,
                figure_id=figure.figure_id,
                bounding_box=figure.bounding_box,
                source_path=figure.image_path,
                metadata={
                    "width": figure.width,
                    "height": figure.height,
                    "format": figure.format,
                    "has_vlm_description": bool(figure.vlm_description),
                },
            )
        )

        # Separate Caption evidence unit for targeted caption retrieval
        if figure.caption:
            evidence_items.append(
                CanonicalEvidence(
                    evidence_id=f"{figure.figure_id}_caption",
                    document_id=doc_id,
                    modality=ModalityType.CAPTION,
                    page=figure.page,
                    section=None,
                    content=figure.caption,
                    caption=figure.caption,
                    figure_id=figure.figure_id,
                    bounding_box=figure.bounding_box,
                    source_path=figure.image_path,
                    metadata={"parent_figure_id": figure.figure_id},
                )
            )

    extracted_doc = ExtractedDocument(
        metadata=metadata,
        text_blocks=text_blocks,
        tables=tables,
        figures=figures,
        evidence_items=evidence_items,
    )

    json_path = out_dir / f"{doc_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(extracted_doc.model_dump_json(indent=2))

    logger.info(f"Persisted structured extraction JSON to {json_path} (Total Evidence Units: {len(evidence_items)})")
    return extracted_doc


def main():
    parser = argparse.ArgumentParser(description="Ingest and decompose PDF into canonical multimodal evidence.")
    parser.add_argument("--pdf", type=str, required=True, help="Path to PDF file to ingest.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save extracted JSON.")
    parser.add_argument("--figures-dir", type=str, default=None, help="Directory to save extracted figures.")
    parser.add_argument("--doc-id", type=str, default=None, help="Custom document ID override.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    doc = ingest_pdf(
        pdf_path=args.pdf,
        output_dir=args.output_dir,
        figures_dir=args.figures_dir,
        document_id=args.doc_id,
    )
    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"Document ID:      {doc.metadata.document_id}")
    print(f"Filename:         {doc.metadata.filename}")
    print(f"Pages:            {doc.metadata.num_pages}")
    print(f"Text Blocks:      {len(doc.text_blocks)}")
    print(f"Tables:           {len(doc.tables)}")
    print(f"Figures:          {len(doc.figures)}")
    print(f"Total Evidence:   {len(doc.evidence_items)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
