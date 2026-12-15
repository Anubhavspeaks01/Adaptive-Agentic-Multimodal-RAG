"""Layout-aware PDF parsing and text block extraction with PyMuPDF + OCR fallback.

Extracts text blocks with precise bounding boxes, font attributes, heading detection,
de-hyphenation across line wraps, margin/footnote filtering, and section hierarchy preservation.
"""

import re
from typing import List, Optional, Tuple
import fitz  # PyMuPDF
from ingestion.ocr import is_page_scanned, run_ocr_on_page
from ingestion.schemas import BoundingBox, ExtractedTextBlock

# Regex to match numbered sections or standard paper headings
SECTION_HEADING_PATTERN = re.compile(
    r"^(\d+(\.\d+)*\.?|[IVXLCDM]+\.|[A-Z]\.)\s+[A-Z][A-Za-z0-9\s\-:]+$"
    r"|^(abstract|introduction|background|related work|methodology|methods|approach|"
    r"experiments|experimental setup|results|evaluation|discussion|conclusion|conclusions|"
    r"references|appendix|acknowledgements)$",
    re.IGNORECASE,
)

NOISE_HEADING_PATTERN = re.compile(
    r"^(arxiv:|preprint|published as|under review|equal contribution|∗|\*|†|‡|\d+$)",
    re.IGNORECASE,
)


def _join_lines_dehyphenated(lines: List[str]) -> str:
    """Join PDF text lines while removing soft line-wrap hyphenation (e.g., 'adapt- ing' -> 'adapting')."""
    if not lines:
        return ""
    merged = lines[0]
    for nxt in lines[1:]:
        nxt_s = nxt.strip()
        if not nxt_s:
            continue
        if merged.endswith("-") and len(merged) >= 2 and merged[-2].isalpha() and nxt_s[0].islower():
            merged = merged[:-1] + nxt_s
        else:
            merged = merged + " " + nxt_s
    return re.sub(r"\s+", " ", merged).strip()


def _detect_median_font_size(page_dict: dict) -> float:
    """Calculate the median font size weighted by character count to establish body font size."""
    sizes = []
    for block in page_dict.get("blocks", []):
        if block.get("type") == 0:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        weight = max(1, len(text) // 10)
                        sizes.extend([span.get("size", 10.0)] * weight)
    if not sizes:
        return 10.0
    sizes.sort()
    return sizes[len(sizes) // 2]


def _is_multi_column(blocks: List[dict], page_width: float) -> bool:
    """Determine if a page uses a multi-column layout by checking horizontal block distribution."""
    if len(blocks) < 4:
        return False
    midpoint = page_width / 2.0
    left_count = 0
    right_count = 0

    for b in blocks:
        if b.get("type") == 0:
            bbox = b.get("bbox", [0, 0, 0, 0])
            block_mid = (bbox[0] + bbox[2]) / 2.0
            if (bbox[2] - bbox[0]) < page_width * 0.7:
                if block_mid < midpoint:
                    left_count += 1
                else:
                    right_count += 1

    return left_count >= 2 and right_count >= 2


def _sort_reading_order(blocks: List[dict], page_width: float) -> List[dict]:
    """Sort text blocks into human reading order, supporting two-column layouts."""
    if not _is_multi_column(blocks, page_width):
        return sorted(blocks, key=lambda b: (round(b["bbox"][1] / 10) * 10, b["bbox"][0]))

    midpoint = page_width / 2.0
    header_blocks = []
    left_column = []
    right_column = []
    footer_blocks = []

    for b in blocks:
        bbox = b["bbox"]
        width = bbox[2] - bbox[0]
        if width > page_width * 0.65:
            if bbox[1] < page_width * 0.4:
                header_blocks.append(b)
            else:
                footer_blocks.append(b)
        elif (bbox[0] + bbox[2]) / 2.0 < midpoint:
            left_column.append(b)
        else:
            right_column.append(b)

    header_blocks.sort(key=lambda b: b["bbox"][1])
    left_column.sort(key=lambda b: b["bbox"][1])
    right_column.sort(key=lambda b: b["bbox"][1])
    footer_blocks.sort(key=lambda b: b["bbox"][1])

    return header_blocks + left_column + right_column + footer_blocks


def _is_margin_or_vertical_noise(block: dict, page_width: float, page_height: float, text: str) -> bool:
    """Detect rotated margin stamps (e.g. arXiv sidebar) or tiny standalone page numbers."""
    bbox = block.get("bbox", [0, 0, 0, 0])
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    # Vertical arXiv banner along far-left/right margin
    if bbox[0] < 45 and w < 35 and h > 100 and "arxiv" in text.lower():
        return True
    # Standalone running page number in header/footer margin
    if text.isdigit() and len(text) <= 3 and (bbox[1] < 45 or bbox[3] > page_height - 45):
        return True
    return False


def parse_page_text_blocks(
    page: fitz.Page,
    page_num: int,
    current_section: Optional[str] = None,
    enable_ocr: bool = False,
) -> Tuple[List[ExtractedTextBlock], Optional[str]]:
    """Parse text blocks on a single page with layout-awareness, de-hyphenation, and optional OCR."""
    if enable_ocr and is_page_scanned(page):
        ocr_blocks = run_ocr_on_page(page, page_num)
        if ocr_blocks:
            return ocr_blocks, current_section

    page_rect = page.rect
    page_width = page_rect.width
    page_height = page_rect.height

    page_dict = page.get_text("dict", flags=fitz.TEXTFLAGS_SEARCH)
    median_size = _detect_median_font_size(page_dict)

    raw_blocks = [b for b in page_dict.get("blocks", []) if b.get("type") == 0]
    sorted_blocks = _sort_reading_order(raw_blocks, page_width)

    extracted_blocks: List[ExtractedTextBlock] = []
    block_counter = 1

    for block in sorted_blocks:
        bbox = block.get("bbox", [0, 0, 0, 0])
        lines_text = []
        max_font_size = 0.0
        dominant_font_name = None
        is_bold = False

        for line in block.get("lines", []):
            line_str = "".join(span.get("text", "") for span in line.get("spans", ""))
            if line_str.strip():
                lines_text.append(line_str.strip())
            for span in line.get("spans", []):
                size = span.get("size", 10.0)
                if size > max_font_size:
                    max_font_size = size
                    dominant_font_name = span.get("font")
                flags = span.get("flags", 0)
                if flags & 2 or "bold" in (span.get("font") or "").lower():
                    is_bold = True

        full_text = _join_lines_dehyphenated(lines_text)
        if not full_text:
            continue
        if _is_margin_or_vertical_noise(block, page_width, page_height, full_text):
            continue

        # Heading detection (guard against footnotes, author symbols, and overly long lines)
        is_heading = False
        is_noise_heading = bool(NOISE_HEADING_PATTERN.match(full_text)) or (
            max_font_size < median_size * 0.90
        )
        if not is_noise_heading and len(full_text) < 120:
            is_size_heading = max_font_size >= (median_size * 1.15)
            is_pattern_heading = bool(SECTION_HEADING_PATTERN.match(full_text[:90].strip()))
            is_short_bold = is_bold and len(full_text) < 70 and not full_text.endswith(".")
            if is_size_heading or is_pattern_heading or is_short_bold:
                is_heading = True
                current_section = full_text

        bounding_box = BoundingBox(
            x0=round(bbox[0], 2),
            y0=round(bbox[1], 2),
            x1=round(bbox[2], 2),
            y1=round(bbox[3], 2),
            page_width=round(page_width, 2),
            page_height=round(page_height, 2),
        )

        extracted_blocks.append(
            ExtractedTextBlock(
                block_id=f"p{page_num}_txt_{block_counter:03d}",
                page=page_num,
                text=full_text,
                section=current_section,
                bounding_box=bounding_box,
                is_heading=is_heading,
                font_size=round(max_font_size, 2),
                font_name=dominant_font_name,
            )
        )
        block_counter += 1

    return extracted_blocks, current_section


def parse_pdf_document_text(pdf_path: str, enable_ocr: bool = False) -> List[ExtractedTextBlock]:
    """Parse all pages of a PDF document in sequence, propagating section hierarchy."""
    doc = fitz.open(pdf_path)
    all_blocks: List[ExtractedTextBlock] = []
    current_section: Optional[str] = "Preamble"

    for page_idx, page in enumerate(doc):
        page_num = page_idx + 1
        blocks, current_section = parse_page_text_blocks(
            page, page_num, current_section, enable_ocr=enable_ocr
        )
        all_blocks.extend(blocks)

    doc.close()
    return all_blocks
