"""Layout-Aware PDF Extraction & Document Ingestion Module.

Extracts text spans, bounding boxes, font attributes (size, weight, family),
and color coordinates (RGB / luminance) to support layout-aware reconstruction
and canvas anti-injection security inspection.
"""

import io
import re
import math
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class TextSpan:
    text: str
    font_name: str = "default"
    font_size: float = 11.0
    is_bold: bool = False
    is_italic: bool = False
    color_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # normalized 0.0 - 1.0
    background_rgb: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    page_number: int = 1


@dataclass
class ParsedDocumentLayout:
    raw_text: str
    cleaned_text: str
    spans: List[TextSpan] = field(default_factory=list)
    page_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)
    has_layout_data: bool = True


class LayoutAwarePDFParser:
    """Enterprise document parser capable of extracting layout geometry,

    colors, font metrics, and embedded streams.
    """

    def __init__(self, min_font_size_pt: float = 2.0):
        self.min_font_size_pt = min_font_size_pt

    def parse_bytes(self, file_bytes: bytes, filename: str = "resume.pdf") -> ParsedDocumentLayout:
        """Parses raw PDF bytes into a layout-structured representation."""
        # Try PyMuPDF (fitz) if available
        try:
            import fitz  # PyMuPDF
            return self._parse_with_pymupdf(file_bytes, filename)
        except ImportError:
            pass

        # Try pdfplumber if available
        try:
            import pdfplumber
            return self._parse_with_pdfplumber(file_bytes, filename)
        except ImportError:
            pass

        # Fallback to robust pure-Python PDF layout stream parser
        return self._parse_with_stream_decoder(file_bytes, filename)

    def _parse_with_pymupdf(self, file_bytes: bytes, filename: str) -> ParsedDocumentLayout:
        import fitz
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        all_spans: List[TextSpan] = []
        full_text_parts: List[str] = []

        for page_num, page in enumerate(doc, start=1):
            text_page = page.get_text("dict")
            for block in text_page.get("blocks", []):
                if "lines" not in block:
                    continue
                for line in block["lines"]:
                    line_spans = []
                    for span in line["spans"]:
                        text = span.get("text", "")
                        if not text:
                            continue
                        color_int = span.get("color", 0)
                        # Extract RGB from 24-bit color integer
                        r = ((color_int >> 16) & 255) / 255.0
                        g = ((color_int >> 8) & 255) / 255.0
                        b = (color_int & 255) / 255.0

                        flags = span.get("flags", 0)
                        is_bold = bool(flags & 2 or "bold" in span.get("font", "").lower())
                        is_italic = bool(flags & 1 or "italic" in span.get("font", "").lower())

                        tspan = TextSpan(
                            text=text,
                            font_name=span.get("font", "unknown"),
                            font_size=float(span.get("size", 10.0)),
                            is_bold=is_bold,
                            is_italic=is_italic,
                            color_rgb=(r, g, b),
                            background_rgb=(1.0, 1.0, 1.0),
                            bbox=tuple(span.get("bbox", (0, 0, 0, 0))),
                            page_number=page_num
                        )
                        all_spans.append(tspan)
                        line_spans.append(text)
                    if line_spans:
                        full_text_parts.append(" ".join(line_spans))

        doc.close()
        full_text = "\n".join(full_text_parts)
        return ParsedDocumentLayout(
            raw_text=full_text,
            cleaned_text=self._clean_text(full_text),
            spans=all_spans,
            page_count=len(doc) if hasattr(doc, "__len__") else 1,
            metadata={"parser": "PyMuPDF", "filename": filename}
        )

    def _parse_with_pdfplumber(self, file_bytes: bytes, filename: str) -> ParsedDocumentLayout:
        import pdfplumber
        all_spans: List[TextSpan] = []
        full_text_parts: List[str] = []

        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if text:
                    full_text_parts.append(text)
                for char in page.chars:
                    all_spans.append(
                        TextSpan(
                            text=char.get("text", ""),
                            font_name=char.get("fontname", "unknown"),
                            font_size=float(char.get("size", 10.0)),
                            is_bold=bool("bold" in char.get("fontname", "").lower()),
                            is_italic=bool("italic" in char.get("fontname", "").lower()),
                            color_rgb=(0.0, 0.0, 0.0),
                            bbox=(float(char.get("x0", 0)), float(char.get("top", 0)),
                                  float(char.get("x1", 0)), float(char.get("bottom", 0))),
                            page_number=page_num
                        )
                    )

        full_text = "\n".join(full_text_parts)
        return ParsedDocumentLayout(
            raw_text=full_text,
            cleaned_text=self._clean_text(full_text),
            spans=all_spans,
            page_count=len(full_text_parts) or 1,
            metadata={"parser": "pdfplumber", "filename": filename}
        )

    def _parse_with_stream_decoder(self, file_bytes: bytes, filename: str) -> ParsedDocumentLayout:
        """Robust pure-Python stream extractor for environments without C-extensions."""
        try:
            decoded_content = file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            decoded_content = str(file_bytes)

        # Regex-based extraction of text streams in PDF (BT ... ET blocks and string literals)
        text_fragments: List[str] = []
        spans: List[TextSpan] = []

        # Find (text) or [(text)] literals
        matches = re.findall(r"\(([^\(\)\\]{1,500})\)", decoded_content)
        if matches:
            text_fragments = [m.replace(r"\n", " ").strip() for m in matches if len(m.strip()) > 0]
        else:
            # Fallback to plain text filtering
            lines = decoded_content.splitlines()
            text_fragments = [l.strip() for l in lines if len(l.strip()) > 1 and not l.strip().startswith("%")]

        raw_text = "\n".join(text_fragments) if text_fragments else decoded_content
        for idx, frag in enumerate(text_fragments):
            spans.append(
                TextSpan(
                    text=frag,
                    font_name="Helvetica",
                    font_size=11.0,
                    bbox=(50.0, float(idx * 15), 500.0, float(idx * 15 + 12)),
                    page_number=1
                )
            )

        return ParsedDocumentLayout(
            raw_text=raw_text,
            cleaned_text=self._clean_text(raw_text),
            spans=spans,
            page_count=1,
            metadata={"parser": "native_stream_decoder", "filename": filename}
        )

    def _clean_text(self, text: str) -> str:
        """Normalizes unicode characters, line endings, and whitespace."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Remove consecutive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
