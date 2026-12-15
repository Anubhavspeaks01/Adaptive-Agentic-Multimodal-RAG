"""Context-aware hierarchical text chunking preserving document traceability."""

import re
from typing import List, Optional
from pydantic import BaseModel, Field
from ingestion.schemas import BoundingBox, ExtractedTextBlock


class ExtractedChunk(BaseModel):
    """A semantically coherent text chunk preserving parent hierarchy and spatial bounding box."""
    chunk_id: str
    document_id: str
    page: int
    section: Optional[str] = None
    text: str
    bounding_box: BoundingBox
    constituent_block_ids: List[str] = Field(default_factory=list)
    word_count: int = 0


def _union_bboxes(boxes: List[BoundingBox]) -> BoundingBox:
    """Compute the union bounding box enclosing all input boxes."""
    if not boxes:
        return BoundingBox(x0=0, y0=0, x1=0, y1=0)
    x0 = min(b.x0 for b in boxes)
    y0 = min(b.y0 for b in boxes)
    x1 = max(b.x1 for b in boxes)
    y1 = max(b.y1 for b in boxes)
    pw = boxes[0].page_width
    ph = boxes[0].page_height
    return BoundingBox(
        x0=round(x0, 2),
        y0=round(y0, 2),
        x1=round(x1, 2),
        y1=round(y1, 2),
        page_width=pw,
        page_height=ph,
    )


def _sentence_aware_overlap(text: str, overlap_words: int) -> str:
    """Select trailing complete sentences (up to overlap_words) for clean chunk continuity."""
    if overlap_words <= 0 or not text:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) > 1:
        selected: List[str] = []
        total_w = 0
        for sent in reversed(sentences):
            w_cnt = len(sent.split())
            if total_w + w_cnt <= max(overlap_words * 2, overlap_words + 15):
                selected.insert(0, sent)
                total_w += w_cnt
            else:
                break
        if selected:
            return " ".join(selected)
    return " ".join(text.split()[-overlap_words:])


def chunk_text_blocks(
    blocks: List[ExtractedTextBlock],
    document_id: str,
    max_words: int = 350,
    overlap_words: int = 40,
) -> List[ExtractedChunk]:
    """Segment extracted text blocks into coherent chunks respecting page and section boundaries."""
    chunks: List[ExtractedChunk] = []
    chunk_counter = 1

    pages = sorted(list(set(b.page for b in blocks)))

    for page_num in pages:
        page_blocks = [b for b in blocks if b.page == page_num]

        current_text_segments: List[str] = []
        current_block_ids: List[str] = []
        current_boxes: List[BoundingBox] = []
        current_section: Optional[str] = None
        current_words = 0

        for block in page_blocks:
            words = block.text.split()
            word_count = len(words)

            section_changed = (
                current_section is not None
                and block.section is not None
                and current_section != block.section
                and current_words >= max(25, max_words // 3)
            )
            buffer_full = (current_words + word_count) > max_words

            if (section_changed or buffer_full) and current_text_segments:
                combined_text = " ".join(current_text_segments)
                chunk_id = f"{document_id}_p{page_num}_chk_{chunk_counter:03d}"
                union_box = _union_bboxes(current_boxes)

                chunks.append(
                    ExtractedChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        page=page_num,
                        section=current_section,
                        text=combined_text,
                        bounding_box=union_box,
                        constituent_block_ids=list(current_block_ids),
                        word_count=len(combined_text.split()),
                    )
                )
                chunk_counter += 1

                if overlap_words > 0 and not section_changed:
                    overlap_str = _sentence_aware_overlap(combined_text, overlap_words)
                    current_text_segments = [overlap_str] if overlap_str else []
                    current_words = len(overlap_str.split()) if overlap_str else 0
                    current_block_ids = [current_block_ids[-1]] if current_block_ids else []
                    current_boxes = [current_boxes[-1]] if current_boxes else []
                else:
                    current_text_segments = []
                    current_block_ids = []
                    current_boxes = []
                    current_words = 0

            current_text_segments.append(block.text)
            current_block_ids.append(block.block_id)
            current_boxes.append(block.bounding_box)
            current_words += word_count
            if block.section:
                current_section = block.section

        if current_text_segments:
            combined_text = " ".join(current_text_segments)
            chunk_id = f"{document_id}_p{page_num}_chk_{chunk_counter:03d}"
            union_box = _union_bboxes(current_boxes)
            chunks.append(
                ExtractedChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    page=page_num,
                    section=current_section,
                    text=combined_text,
                    bounding_box=union_box,
                    constituent_block_ids=list(current_block_ids),
                    word_count=len(combined_text.split()),
                )
            )
            chunk_counter += 1

    return chunks
