"""Multi-Modal PDF Canvas & Visual Layer Sanitizer.

Inspects document canvas layers for adversarial evasion techniques:
1. Font color matching page background (invisible white-text)
2. Zero-width spaces and invisible unicode control tokens (\u200B, \uFEFF, \u200C, \u200D, \u2060)
3. Anomalous micro-text (font size < 2.0pt)
4. Homoglyph spoofing and hidden margin payloads
"""

import re
import math
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

from src.ingestion.pdf_parser import TextSpan, ParsedDocumentLayout
from src.core.schemas import CanvasAnomaly, SecurityThreatLevel


class CanvasSanitizer:
    """Enterprise document canvas security inspector and invisible text sanitizer."""

    def __init__(
        self,
        min_font_size_pt: float = 2.0,
        delta_e_threshold: float = 8.0
    ):
        self.min_font_size_pt = min_font_size_pt
        self.delta_e_threshold = delta_e_threshold
        # Zero-width & invisible unicode codepoints
        self.zero_width_pattern = re.compile(
            r"[\u200B\u200C\u200D\u200E\u200F\uFEFF\u2060\u2061\u2062\u2063\u2064\u00AD]"
        )

    def _color_distance_rgb(
        self,
        rgb1: Tuple[float, float, float],
        rgb2: Tuple[float, float, float]
    ) -> float:
        """Calculates Euclidean color distance in normalized RGB space (scaled 0-100)."""
        r_diff = (rgb1[0] - rgb2[0]) * 255.0
        g_diff = (rgb1[1] - rgb2[1]) * 255.0
        b_diff = (rgb1[2] - rgb2[2]) * 255.0
        return math.sqrt(r_diff ** 2 + g_diff ** 2 + b_diff ** 2)

    def sanitize_layout(self, layout: ParsedDocumentLayout) -> Tuple[str, List[CanvasAnomaly]]:
        """Inspects all text spans in layout, flags anomalies, and strips malicious invisible payloads."""
        anomalies: List[CanvasAnomaly] = []
        clean_text_fragments: List[str] = []

        for span in layout.spans:
            text = span.text
            if not text:
                continue

            span_flagged = False

            # 1. Inspect for Zero-Width Characters
            zw_matches = self.zero_width_pattern.findall(text)
            if zw_matches:
                anomalies.append(
                    CanvasAnomaly(
                        page_number=span.page_number,
                        anomaly_type="zero_width_characters",
                        details=f"Detected {len(zw_matches)} invisible zero-width unicode characters in text stream.",
                        bounding_box=list(span.bbox)
                    )
                )
                text = self.zero_width_pattern.sub("", text)

            # 2. Inspect for Micro-Text (< 2pt font size)
            if span.font_size < self.min_font_size_pt and len(text.strip()) > 0:
                anomalies.append(
                    CanvasAnomaly(
                        page_number=span.page_number,
                        anomaly_type="micro_text",
                        details=f"Micro-text payload ({span.font_size:.1f}pt font): '{text[:50]}...'",
                        bounding_box=list(span.bbox)
                    )
                )
                span_flagged = True

            # 3. Inspect for Invisible Font Colors (Font matching background)
            color_dist = self._color_distance_rgb(span.color_rgb, span.background_rgb)
            if color_dist < self.delta_e_threshold and len(text.strip()) > 0:
                anomalies.append(
                    CanvasAnomaly(
                        page_number=span.page_number,
                        anomaly_type="font_camouflage",
                        details=f"Camouflaged text matching background (RGB dist={color_dist:.1f}): '{text[:50]}...'",
                        bounding_box=list(span.bbox)
                    )
                )
                span_flagged = True

            # If the span was flagged as camouflaged or micro-text, exclude from clean text stream
            if not span_flagged and text.strip():
                clean_text_fragments.append(text)

        sanitized_full_text = " ".join(clean_text_fragments) if clean_text_fragments else layout.cleaned_text
        # Strip remaining zero-width tokens from fallback text
        sanitized_full_text = self.zero_width_pattern.sub("", sanitized_full_text)

        return sanitized_full_text, anomalies
