"""Canonical Evidence and Document Ingestion Schemas.

Defines the core data models for multimodal elements (text, tables, figures, captions)
preserving spatial coordinates, hierarchy, and traceability.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModalityType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    CAPTION = "caption"


class BoundingBox(BaseModel):
    """Bounding box coordinates on a page (x0, y0, x1, y1) in PDF points."""
    x0: float
    y0: float
    x1: float
    y1: float
    page_width: Optional[float] = None
    page_height: Optional[float] = None

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def coordinates(self) -> List[float]:
        return [self.x0, self.y0, self.x1, self.y1]


class CanonicalEvidence(BaseModel):
    """Canonical schema for any retrieved or extracted multimodal evidence unit."""
    evidence_id: str = Field(description="Unique identifier for the evidence unit (e.g. doc1_p2_txt_001)")
    document_id: str = Field(description="Identifier or hash of the parent document")
    modality: ModalityType = Field(description="Modality of evidence: text, table, image, caption")
    page: int = Field(description="1-indexed page number in the original document")
    section: Optional[str] = Field(default=None, description="Section heading hierarchy if detected")
    content: str = Field(description="Text content, table markdown/CSV, or figure description")
    caption: Optional[str] = Field(default=None, description="Caption associated with image or table")
    figure_id: Optional[str] = Field(default=None, description="Associated figure ID if modality is image or caption")
    table_id: Optional[str] = Field(default=None, description="Associated table ID if modality is table")
    bounding_box: Optional[BoundingBox] = Field(default=None, description="Spatial coordinates on the page")
    source_path: Optional[str] = Field(default=None, description="File path to the original document or extracted image")
    embedding_id: Optional[str] = Field(default=None, description="Vector store embedding key")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Extensible dictionary for custom attributes")


class ExtractedTextBlock(BaseModel):
    """Raw text block extracted during PDF layout parsing."""
    block_id: str
    page: int
    text: str
    section: Optional[str] = None
    bounding_box: BoundingBox
    is_heading: bool = False
    font_size: float = 0.0
    font_name: Optional[str] = None


class ExtractedTable(BaseModel):
    """Structured table extracted from document."""
    table_id: str
    page: int
    bounding_box: BoundingBox
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    raw_csv: str = ""
    markdown: str = ""
    caption: Optional[str] = None
    num_rows: int = 0
    num_cols: int = 0


class ExtractedFigure(BaseModel):
    """Figure or chart extracted and saved from document."""
    figure_id: str
    page: int
    bounding_box: BoundingBox
    image_path: str
    caption: Optional[str] = None
    width: int = 0
    height: int = 0
    format: str = "png"
    vlm_description: Optional[str] = None


class DocumentMetadata(BaseModel):
    """High-level metadata of the ingested document."""
    document_id: str
    filename: str
    num_pages: int
    file_size_bytes: int = 0
    title: Optional[str] = None
    authors: Optional[str] = None
    creation_date: Optional[str] = None
    is_scanned: bool = False
    ingestion_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ExtractedDocument(BaseModel):
    """Complete structured representation of an ingested document."""
    metadata: DocumentMetadata
    text_blocks: List[ExtractedTextBlock] = Field(default_factory=list)
    tables: List[ExtractedTable] = Field(default_factory=list)
    figures: List[ExtractedFigure] = Field(default_factory=list)
    evidence_items: List[CanonicalEvidence] = Field(default_factory=list)
