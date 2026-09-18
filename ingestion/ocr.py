"""OCR engine and scanned page detection interface."""

import logging
import shutil
from typing import List, Optional
import fitz
from ingestion.schemas import BoundingBox, ExtractedTextBlock

logger = logging.getLogger(__name__)


def is_page_scanned(page: fitz.Page, min_char_threshold: int = 40) -> bool:
    """Check whether a PDF page appears to be a scanned image lacking embedded text layer."""
    text = page.get_text("text").strip()
    if len(text) >= min_char_threshold:
        return False
    # If page has little text but contains at least one large image, it is likely scanned
    images = page.get_images()
    return len(images) > 0


def run_ocr_on_page(
    page: fitz.Page,
    page_num: int,
    language: str = "eng",
) -> List[ExtractedTextBlock]:
    """Execute OCR on a scanned page if OCR binaries are available, or return fallback warning."""
    has_tesseract = shutil.which("tesseract") is not None

    if not has_tesseract:
        logger.warning(
            f"Page {page_num} appears scanned, but tesseract OCR is not installed on system. "
            "Install tesseract via 'brew install tesseract' or 'apt-get install tesseract-ocr' for OCR."
        )
        return []

    try:
        import pytesseract
        from PIL import Image
        import io

        # Render page to high-res image
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))

        ocr_data = pytesseract.image_to_data(img, lang=language, output_type=pytesseract.Output.DICT)
        blocks: List[ExtractedTextBlock] = []
        block_counter = 1

        scale_x = page.rect.width / max(1, pix.width)
        scale_y = page.rect.height / max(1, pix.height)

        # Aggregate words by block_num
        current_block_id = -1
        current_words: List[str] = []
        current_bbox: Optional[List[float]] = None

        for i in range(len(ocr_data["text"])):
            text = ocr_data["text"][i].strip()
            if not text:
                continue

            b_id = ocr_data["block_num"][i]
            x, y, w, h = (
                ocr_data["left"][i] * scale_x,
                ocr_data["top"][i] * scale_y,
                ocr_data["width"][i] * scale_x,
                ocr_data["height"][i] * scale_y,
            )

            if b_id != current_block_id:
                if current_words and current_bbox:
                    full_text = " ".join(current_words).strip()
                    blocks.append(
                        ExtractedTextBlock(
                            block_id=f"p{page_num}_ocr_{block_counter:03d}",
                            page=page_num,
                            text=full_text,
                            section="Scanned Content",
                            bounding_box=BoundingBox(
                                x0=round(current_bbox[0], 2),
                                y0=round(current_bbox[1], 2),
                                x1=round(current_bbox[2], 2),
                                y1=round(current_bbox[3], 2),
                                page_width=round(page.rect.width, 2),
                                page_height=round(page.rect.height, 2),
                            ),
                            is_heading=False,
                            font_size=10.0,
                        )
                    )
                    block_counter += 1
                current_block_id = b_id
                current_words = [text]
                current_bbox = [x, y, x + w, y + h]
            else:
                current_words.append(text)
                if current_bbox:
                    current_bbox[0] = min(current_bbox[0], x)
                    current_bbox[1] = min(current_bbox[1], y)
                    current_bbox[2] = max(current_bbox[2], x + w)
                    current_bbox[3] = max(current_bbox[3], y + h)

        if current_words and current_bbox:
            blocks.append(
                ExtractedTextBlock(
                    block_id=f"p{page_num}_ocr_{block_counter:03d}",
                    page=page_num,
                    text=" ".join(current_words).strip(),
                    section="Scanned Content",
                    bounding_box=BoundingBox(
                        x0=round(current_bbox[0], 2),
                        y0=round(current_bbox[1], 2),
                        x1=round(current_bbox[2], 2),
                        y1=round(current_bbox[3], 2),
                        page_width=round(page.rect.width, 2),
                        page_height=round(page.rect.height, 2),
                    ),
                    is_heading=False,
                    font_size=10.0,
                )
            )

        return blocks

    except Exception as e:
        logger.warning(f"Failed to run OCR on page {page_num}: {e}")
        return []
