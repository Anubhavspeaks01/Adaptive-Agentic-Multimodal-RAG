"""Document metadata and document identifier utilities."""

import hashlib
from pathlib import Path
from typing import Optional
import fitz  # PyMuPDF
from ingestion.schemas import DocumentMetadata


def compute_file_sha256(file_path: str) -> str:
    """Compute SHA-256 hash of a file to generate a deterministic document ID."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()[:16]


def extract_document_metadata(pdf_path: str, doc_id_override: Optional[str] = None) -> DocumentMetadata:
    """Extract document-level metadata from PDF header and inspect for scanned pages."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    file_size = path.stat().st_size
    doc_id = doc_id_override or f"doc_{compute_file_sha256(pdf_path)}"

    doc = fitz.open(pdf_path)
    num_pages = len(doc)
    pdf_meta = doc.metadata or {}

    title = pdf_meta.get("title") or path.stem
    author = pdf_meta.get("author")
    creation_date = pdf_meta.get("creationDate")

    # Scanned document heuristic: check text character count across pages
    total_chars = 0
    for page in doc:
        total_chars += len(page.get_text("text").strip())
    doc.close()

    avg_chars_per_page = total_chars / max(1, num_pages)
    is_scanned = avg_chars_per_page < 50

    return DocumentMetadata(
        document_id=doc_id,
        filename=path.name,
        num_pages=num_pages,
        file_size_bytes=file_size,
        title=title,
        authors=author,
        creation_date=creation_date,
        is_scanned=is_scanned,
    )
