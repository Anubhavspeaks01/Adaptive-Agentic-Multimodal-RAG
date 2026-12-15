"""Figure and chart extraction with spatial clipping and caption association.

Supports both raster bitmap images and vector-drawn diagrams/charts (common in LaTeX/arXiv),
preserving bounding boxes, high-resolution PNG clips, and linking captions.
"""

from pathlib import Path
import re
from typing import List, Optional
import fitz  # PyMuPDF
from ingestion.schemas import BoundingBox, ExtractedFigure

FIGURE_CAPTION_PATTERN = re.compile(
    r"^((Figure|Fig\.|Chart)\s*\d+[:\.\-]?\s*.+)",
    re.IGNORECASE,
)


def _find_figure_caption(
    page: fitz.Page,
    figure_bbox: fitz.Rect,
    vertical_margin: float = 80.0,
) -> Optional[str]:
    """Scan text blocks immediately below or above the figure rectangle to associate figure captions."""
    blocks = page.get_text("blocks")
    closest_caption = None
    min_distance = float("inf")

    for b in blocks:
        text = b[4].strip()
        match = FIGURE_CAPTION_PATTERN.search(text)
        if match:
            caption_text = match.group(1).replace("\n", " ").strip()
            dist_below = b[1] - figure_bbox.y1
            dist_above = figure_bbox.y0 - b[3]

            if 0 <= dist_below <= vertical_margin and dist_below < min_distance:
                min_distance = dist_below
                closest_caption = caption_text
            elif 0 <= dist_above <= vertical_margin and (dist_above + 10.0) < min_distance:
                min_distance = dist_above + 10.0
                closest_caption = caption_text

    return closest_caption


def _extract_vector_figures_from_captions(
    page: fitz.Page,
    page_num: int,
    document_id: str,
    output_dir: Path,
    seen_rects: List[fitz.Rect],
    fig_counter_start: int = 1,
    min_width: float = 60.0,
    min_height: float = 40.0,
    render_dpi: int = 150,
) -> List[ExtractedFigure]:
    """Detect vector-rendered figures/plots located adjacent to figure captions."""
    vector_figures: List[ExtractedFigure] = []
    page_rect = page.rect
    drawings = [fitz.Rect(d["rect"]) for d in page.get_drawings() if not fitz.Rect(d["rect"]).is_empty]
    blocks = page.get_text("blocks")
    fig_counter = fig_counter_start

    for b in blocks:
        text = b[4].strip().replace("\n", " ")
        m = FIGURE_CAPTION_PATTERN.match(text)
        if not m:
            continue

        cap_rect = fitz.Rect(b[:4])
        caption_str = text

        # Check if a raster image already covered this caption
        if any(sr.intersects(cap_rect) or (0 <= cap_rect.y0 - sr.y1 <= 80) for sr in seen_rects):
            continue

        # Look for vector drawings directly above caption (within 400 points)
        relevant_drawings = [
            dr for dr in drawings
            if dr.y1 <= cap_rect.y0 + 10
            and dr.y0 >= cap_rect.y0 - 450
            and abs((dr.x0 + dr.x1) / 2.0 - (cap_rect.x0 + cap_rect.x1) / 2.0) < 250
        ]

        # If not above, check if drawings are directly below caption
        if not relevant_drawings:
            relevant_drawings = [
                dr for dr in drawings
                if dr.y0 >= cap_rect.y1 - 10
                and dr.y1 <= cap_rect.y1 + 450
                and abs((dr.x0 + dr.x1) / 2.0 - (cap_rect.x0 + cap_rect.x1) / 2.0) < 250
            ]

        if not relevant_drawings:
            continue

        # Compute union bounding box
        union_r = relevant_drawings[0]
        for dr in relevant_drawings[1:]:
            union_r |= dr

        # Add small padding
        padded_r = fitz.Rect(
            max(0, union_r.x0 - 4),
            max(0, union_r.y0 - 4),
            min(page_rect.width, union_r.x1 + 4),
            min(page_rect.height, union_r.y1 + 4),
        )

        if padded_r.width < min_width or padded_r.height < min_height:
            continue

        # Avoid duplicates
        if any(padded_r.intersects(sr) and abs(padded_r.width - sr.width) < 20 for sr in seen_rects):
            continue

        seen_rects.append(padded_r)
        figure_id = f"{document_id}_p{page_num}_fig_{fig_counter:02d}"
        filepath = output_dir / f"{figure_id}.png"

        zoom = render_dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=padded_r)
        pix.save(str(filepath))

        bounding_box = BoundingBox(
            x0=round(padded_r.x0, 2),
            y0=round(padded_r.y0, 2),
            x1=round(padded_r.x1, 2),
            y1=round(padded_r.y1, 2),
            page_width=round(page_rect.width, 2),
            page_height=round(page_rect.height, 2),
        )

        vector_figures.append(
            ExtractedFigure(
                figure_id=figure_id,
                page=page_num,
                bounding_box=bounding_box,
                image_path=str(filepath),
                caption=caption_str,
                width=pix.width,
                height=pix.height,
                format="png",
            )
        )
        fig_counter += 1

    return vector_figures


def extract_page_figures(
    page: fitz.Page,
    page_num: int,
    document_id: str,
    output_dir: str = "data/figures",
    min_width: float = 60.0,
    min_height: float = 40.0,
    render_dpi: int = 150,
) -> List[ExtractedFigure]:
    """Extract figures from a single page, supporting both raster images and vector diagrams."""
    extracted_figures: List[ExtractedFigure] = []
    page_rect = page.rect
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    seen_rects: List[fitz.Rect] = []
    fig_counter = 1

    # 1. Raster image extraction
    image_list = page.get_images(full=True)
    for img_info in image_list:
        xref = img_info[0]
        rects = page.get_image_rects(xref)

        for rect in rects:
            if any(rect.intersects(sr) and abs(rect.width - sr.width) < 5 for sr in seen_rects):
                continue

            clipped_rect = rect & page_rect
            if clipped_rect.is_empty or clipped_rect.width < min_width or clipped_rect.height < min_height:
                continue

            seen_rects.append(clipped_rect)
            figure_id = f"{document_id}_p{page_num}_fig_{fig_counter:02d}"
            filepath = out_path / f"{figure_id}.png"

            zoom = render_dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, clip=clipped_rect)
            pix.save(str(filepath))

            caption = _find_figure_caption(page, clipped_rect)

            bounding_box = BoundingBox(
                x0=round(clipped_rect.x0, 2),
                y0=round(clipped_rect.y0, 2),
                x1=round(clipped_rect.x1, 2),
                y1=round(clipped_rect.y1, 2),
                page_width=round(page_rect.width, 2),
                page_height=round(page_rect.height, 2),
            )

            extracted_figures.append(
                ExtractedFigure(
                    figure_id=figure_id,
                    page=page_num,
                    bounding_box=bounding_box,
                    image_path=str(filepath),
                    caption=caption,
                    width=pix.width,
                    height=pix.height,
                    format="png",
                )
            )
            fig_counter += 1

    # 2. Vector figure extraction (diagrams, plots, TikZ)
    vector_figs = _extract_vector_figures_from_captions(
        page=page,
        page_num=page_num,
        document_id=document_id,
        output_dir=out_path,
        seen_rects=seen_rects,
        fig_counter_start=fig_counter,
        min_width=min_width,
        min_height=min_height,
        render_dpi=render_dpi,
    )
    extracted_figures.extend(vector_figs)

    return extracted_figures


def enrich_figures_with_vlm(
    figures: List[ExtractedFigure],
    llm_client=None,
    max_figures: int = 25,
) -> List[ExtractedFigure]:
    """Generate structured VLM descriptions for extracted charts, plots, and architecture diagrams.

    Populates `figure.vlm_description` when a multimodal LLM API (e.g., Gemini) is active.
    """
    if not figures:
        return figures

    try:
        from generation.llm_client import MultimodalLLMClient
        client = llm_client or MultimodalLLMClient()
        if not client.is_available:
            return figures
    except Exception:
        return figures

    for fig in figures[:max_figures]:
        if fig.vlm_description:
            continue
        if not fig.image_path or not Path(fig.image_path).is_file():
            continue

        caption_ctx = f"Known caption: {fig.caption}\n" if fig.caption else ""
        prompt = (
            f"{caption_ctx}"
            "Analyze this figure/chart/diagram from a document. Provide a concise, information-dense "
            "description covering: (1) figure/chart type, (2) axes, labels, legend, or architecture components, "
            "and (3) exact numerical values, trends, or comparisons shown. Do not speculate beyond what is visible."
        )
        resp = client.generate(
            prompt=prompt,
            system_prompt="You are a precise scientific and financial figure transcription assistant.",
            image_paths=[fig.image_path],
            temperature=0.0,
            max_tokens=450,
        )
        if resp and resp.text:
            fig.vlm_description = resp.text.strip()

    return figures


def extract_pdf_document_figures(
    pdf_path: str,
    document_id: str,
    output_dir: str = "data/figures",
    min_width: float = 60.0,
    min_height: float = 40.0,
    render_dpi: int = 150,
) -> List[ExtractedFigure]:
    """Extract figures across all pages of a PDF document."""
    doc = fitz.open(pdf_path)
    all_figures: List[ExtractedFigure] = []

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        figures = extract_page_figures(
            page=page,
            page_num=page_num,
            document_id=document_id,
            output_dir=output_dir,
            min_width=min_width,
            min_height=min_height,
            render_dpi=render_dpi,
        )
        all_figures.extend(figures)

    doc.close()
    return all_figures
