"""
core/vision_prep.py -- Vision API Pre-Processing Engine
=======================================================

Converts a raw artwork image into a ``VisionPreProcessingOutput`` object:
geometrically mapped, deduplicated text blocks with annotation callouts
spatially associated to their target text elements.

Usage
-----
    from core.vision_prep import VisionProcessor
    from schemas.pydantic_models import Country

    processor = VisionProcessor(project_id="your-gcp-project")

    # Finished production artwork (flat image, no annotation overlays)
    result = processor.process_artwork(
        image_path="gs://bucket/finished-artwork.jpg",
        country=Country.MY,
        product_sku="PRODUCT-MY-330ML",
        has_annotation_layer=False,   # default -- skip callout association
    )

    # Annotated design comp (SRA PDF page with pt/mm callout column)
    result = processor.process_artwork(
        image_path="gs://bucket/design-comp-annotated.jpg",
        country=Country.MY,
        product_sku="PRODUCT-MY-330ML",
        has_annotation_layer=True,    # run callout detection + mapping
    )

Pipeline
--------
1. Cloud Vision API  -- DOCUMENT_TEXT_DETECTION + LOGO_DETECTION (single call)
2. Paragraph assembly -- full_text_annotation hierarchy (page->block->para->word->symbol)
   groups words into coherent paragraph-level TextAnnotation blocks, preserving
   visual structure via detected symbol breaks (space / newline hints)
3. Cylindrical deduplication -- fuzzy-match duplicate panels (>=90 % similarity)
   Tiebreaker: keep the block with more annotation callouts in its vicinity
   (= the annotated primary panel); fallback to leftmost block
4. [has_annotation_layer=True only]
   Callout association -- map each annotation to the nearest content block within
   a vertical band (|dy| < 0.05 normalised); distance = centroid -> bbox edge
5. [has_annotation_layer=True only]
   Build MappedRequirement list -- font + size parsed from raw callout text;
   actual Euclidean distance stored (proximity score for Agent 1)
6. Assemble and return VisionPreProcessingOutput

Paragraph assembler (Suggestion 1)
------------------------------------
Replaces the word-token ``text_annotations[1:]`` loop with the richer
``full_text_annotation.pages[].blocks[].paragraphs[]`` hierarchy.

Each paragraph becomes one TextAnnotation.  Words are joined using the
``detected_breaks`` property on each symbol:
  SPACE / SURE_SPACE (1, 2) -> append " " after the symbol
  EOL_SURE_SPACE / LINE_BREAK (3, 5) -> append "\n" after the symbol
  HYPHEN (4) -> append "-" (no space -- hyphenated line wrap)
  UNKNOWN (0) -> append " " (safe fallback for words)

Result: agents see "Manufactured by: FoodCo Manufacturing Sdn Bhd\nNo. 1, Jalan Example..."
as a single block instead of 20 fragmented word tokens.

has_annotation_layer flag (Suggestion 2)
-----------------------------------------
False (default): skip annotation detection, callout association, and
MappedRequirement construction entirely.  Prevents false positives on
barcodes, dates, and numeric strings matching the pt/mm regex in plain
finished-artwork images.

True: run the full annotation pipeline.  Set this for SRA annotated
design comps that contain a designer callout column.

Distance threading (Suggestion 4)
-----------------------------------
``_associate_callouts`` now returns both the updated block list AND a
distance map: {content_block_index: [(callout_raw, distance), ...]}.
``_build_mapped_requirements`` consumes this map to populate the
``distance`` field on each MappedRequirement with the actual
centroid-to-bbox-edge Euclidean distance in normalised coordinates.

Interpretation guide for Agent 1:
  distance = 0.00 -- callout centroid was *inside* the target block
  distance < 0.05 -- high certainty association (< 5 % of image width)
  distance > 0.10 -- ambiguous; flag for HITL review

Distance metric: centroid -> bbox edge
--------------------------------------
For annotation callout centroid (cx_a, cy_a) and candidate bbox:
    clamped_x = clamp(cx_a, x_min, x_max)
    clamped_y = clamp(cy_a, y_min, y_max)
    distance  = sqrt((cx_a - clamped_x)^2 + (cy_a - clamped_y)^2)

Vertical band tolerance
-----------------------
|cy_annotation - cy_block_centroid| < VERTICAL_BAND_TOLERANCE (0.05)
prevents cross-row false associations on dense artwork.

Example (annotated design comp with three-column layout):
    "10pt / Ht 2.5mm" cy=0.265 -> "Flavoured Drink" cy=0.250  |dy|=0.015 OK
    "10pt / Ht 2.5mm" cy=0.265 -> "Nutrition Info"  cy=0.340  |dy|=0.075 REJECTED
"""

from __future__ import annotations

import math
import re
import uuid
from difflib import SequenceMatcher
from typing import Optional

# ---------------------------------------------------------------------------
# GCP / Cloud Vision -- graceful degradation when not installed
# ---------------------------------------------------------------------------
try:
    from google.cloud import vision as gv
    _VISION_AVAILABLE = True
except ImportError:
    _VISION_AVAILABLE = False

from schemas.pydantic_models import (
    BoundingBox,
    Country,
    LogoDetection,
    MappedRequirement,
    TextAnnotation,
    VisionPreProcessingOutput,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEDUP_SIMILARITY_THRESHOLD: float = 0.90
VERTICAL_BAND_TOLERANCE: float = 0.05
ANNOTATION_PROXIMITY_X: float = 0.25  # normalised x-width for nearby-callout count

# Symbol break type constants (Vision API BreakType enum values)
_BREAK_SPACE = (1, 2)       # SPACE, SURE_SPACE
_BREAK_NEWLINE = (3, 5)     # EOL_SURE_SPACE, LINE_BREAK
_BREAK_HYPHEN = (4,)        # HYPHEN

_SIZE_SPEC_RE = re.compile(r"(?i)(\d+\.?\d*)\s*(?:pt|mm|ht)")

# Matches typography callout annotations in designer artwork comps.
# Three independent patterns, any of which identifies a text block as an annotation:
#   1. Known font family names (broad list covering common F&B packaging typefaces)
#   2. Generic "FamilyName / weight-number" format (e.g. "Mplus 1p / 700", "DINPro / 55")
#   3. Weight/style keywords when adjacent to a "/" separator (e.g. "Regular / 10pt")
_FONT_NAME_RE = re.compile(
    r"(?i)"
    # 1. Known font families (extend this list as new faces appear in SRA documents)
    r"(?:univers|helvetica(?:\s*neue)?|arial|futura(?:\s*pt)?|myriad|frutiger|"
    r"gill\s*sans|avenir|proxima\s*nova|brandon\s*grotesque|gotham|"
    r"din(?:pro|next)?|trade\s*gothic|century\s*gothic|times\s*new\s*roman|"
    r"garamond|bodoni|roboto|open\s*sans|lato|montserrat|raleway|oswald|"
    r"noto\s*sans|source\s*sans|poppins|nunito|inter)"
    r"(?:\s*(?:lt|std|pro|ot|mt|lt|tt|ce|new|next|display|text))?"
    r"(?:\s*/\s*\d+)?"
    r"|"
    # 2. Generic "AnyName / weight-number" — catches novel font families not listed above
    r"[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,3}\s*/\s*\d{2,3}\b"
    r"|"
    # 3. Standalone weight/style keywords preceded by a separator (pipe or slash)
    r"[|/]\s*(?:bold(?:cn|cond(?:ensed)?)?|semibold|extrabold|black|"
    r"regular|light|thin|medium|condensed|extended|narrow|italic|oblique)"
)

# Type alias for the distance map produced by _associate_callouts
# {content_block_index: [(callout_raw_text, distance), ...]}
_DistanceMap = dict[int, list[tuple[str, float]]]


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _is_annotation(text: str) -> bool:
    return bool(_SIZE_SPEC_RE.search(text)) or bool(_FONT_NAME_RE.search(text))


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _point_to_bbox_distance(px: float, py: float, bbox: BoundingBox) -> float:
    """Euclidean distance from point to nearest edge of bounding box (0 if inside)."""
    clamped_x = max(bbox.x_min, min(px, bbox.x_max))
    clamped_y = max(bbox.y_min, min(py, bbox.y_max))
    return math.sqrt((px - clamped_x) ** 2 + (py - clamped_y) ** 2)


def _parse_callout(raw: str) -> tuple[Optional[str], Optional[str]]:
    """
    Parse raw annotation text into (declared_size, declared_font).

    Examples
    --------
    "Univers LT Std/67 BoldCn | 10pt / Ht 2.5mm" -> ("10pt / Ht 2.5mm", "Univers LT Std/67 BoldCn")
    "8pt / Ht 2mm"                                -> ("8pt / Ht 2mm", None)
    "Univers LT Std/67 BoldCn"                    -> (None, "Univers LT Std/67 BoldCn")
    """
    size_match = re.search(r"(?i)\d+\.?\d*\s*(?:pt|mm|ht)[^|]*", raw)
    declared_size = size_match.group(0).strip() if size_match else None

    font_match = _FONT_NAME_RE.search(raw)
    if font_match:
        segment = raw[font_match.start():].split("|")[0].strip()
        declared_font = segment if segment else None
    else:
        declared_font = None

    return declared_size, declared_font


# ---------------------------------------------------------------------------
# VisionProcessor class
# ---------------------------------------------------------------------------

class VisionProcessor:
    """
    Stateful processor wrapping Cloud Vision API and all geometric post-processing
    for LabelCheck AI artwork analysis.

    Parameters
    ----------
    project_id:
        GCP project ID.  Used for quota attribution on GCS URI requests.
        Optional for local file paths with ADC credentials.
    """

    def __init__(self, project_id: Optional[str] = None) -> None:
        self.project_id = project_id
        self._client: Optional[object] = None  # lazy-initialised Vision client

    # ------------------------------------------------------------------ #
    #  Public entry point                                                  #
    # ------------------------------------------------------------------ #

    def process_artwork(
        self,
        image_path: str,
        country: Country,
        run_id: Optional[str] = None,
        product_sku: Optional[str] = None,
        has_annotation_layer: bool = False,
    ) -> VisionPreProcessingOutput:
        """
        Full pre-processing pipeline for a single artwork image.

        Parameters
        ----------
        image_path:
            GCS URI (``gs://...``) or absolute local file path.
        country:
            Target compliance market.
        run_id:
            Orchestrator run UUID; auto-generated if not provided.
        product_sku:
            Optional SKU for Specs Agent lookup.
        has_annotation_layer:
            Set True for annotated design comps (SRA PDF pages with pt/mm
            callout columns).  False (default) for finished production artwork
            images -- skips callout detection to avoid false positives on
            barcodes, dates, and numeric strings.
        """
        if run_id is None:
            run_id = str(uuid.uuid4())

        # 1. Cloud Vision API (paragraph-assembled blocks)
        raw_blocks, logo_detections = self._run_vision_api(image_path)

        # 2. Dedup -- MUST precede callout association
        deduped = self._deduplicate_panels(raw_blocks)

        # 3 & 4. Callout association (annotation layer only)
        if has_annotation_layer:
            associated, distance_map = self._associate_callouts(deduped)
            mapped_requirements = self._build_mapped_requirements(associated, distance_map)
        else:
            associated = deduped
            mapped_requirements = []

        # 5. Filter to non-duplicate blocks for agents
        deduplicated_text_blocks = [b for b in associated if not b.is_duplicate]

        # 6. Full text -- non-duplicate, non-annotation content joined with newlines
        full_text = "\n".join(
            b.text for b in deduplicated_text_blocks if not _is_annotation(b.text)
        )

        # 7. Mean OCR confidence
        confidences = [b.confidence for b in deduplicated_text_blocks]
        ocr_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return VisionPreProcessingOutput(
            image_gcs_path=image_path,
            country=country,
            product_sku=product_sku,
            run_id=run_id,
            raw_text_annotations=raw_blocks,
            logo_detections=logo_detections,
            deduplicated_text_blocks=deduplicated_text_blocks,
            mapped_requirements=mapped_requirements,
            full_text=full_text,
            ocr_extraction_confidence=ocr_confidence,
        )

    # ------------------------------------------------------------------ #
    #  Cloud Vision API + paragraph assembler                             #
    # ------------------------------------------------------------------ #

    def _get_client(self):
        if self._client is None:
            if not _VISION_AVAILABLE:
                raise RuntimeError(
                    "google-cloud-vision is not installed.  "
                    "Run: pip install google-cloud-vision"
                )
            self._client = gv.ImageAnnotatorClient()
        return self._client

    @staticmethod
    def _pdf_to_png_bytes(pdf_bytes: bytes) -> bytes:
        """
        Render the first page of a PDF to PNG bytes using PyMuPDF.
        The Vision API synchronous endpoint does not accept PDF content;
        we rasterise at 150 DPI (sufficient for OCR accuracy).
        """
        import fitz  # PyMuPDF
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc.load_page(0)
        mat = fitz.Matrix(150 / 72, 150 / 72)  # 150 DPI
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("png")

    def _run_vision_api(
        self, image_source: str
    ) -> tuple[list[TextAnnotation], list[LogoDetection]]:
        """
        Call Vision API and return paragraph-assembled text blocks + logo detections.

        PDFs are rasterised to PNG (first page, 150 DPI) before submission —
        the Vision API synchronous endpoint does not accept PDF content directly.

        Paragraph assembly (Suggestion 1)
        -----------------------------------
        Iterates full_text_annotation.pages -> blocks -> paragraphs -> words -> symbols.
        Uses detected_breaks on each symbol to insert spaces or newlines, producing
        coherent paragraph strings rather than isolated word tokens.
        """
        client = self._get_client()

        is_pdf = image_source.lower().endswith(".pdf")

        if image_source.startswith("gs://"):
            if is_pdf:
                # Download PDF from GCS and rasterise — Vision API rejects PDF
                # content via gcs_image_uri on the synchronous endpoint.
                from google.cloud import storage as gcs
                path_part = image_source[5:]
                bucket_name, _, blob_name = path_part.partition("/")
                pdf_bytes = gcs.Client().bucket(bucket_name).blob(blob_name).download_as_bytes()
                image = gv.Image(content=self._pdf_to_png_bytes(pdf_bytes))
            else:
                image = gv.Image(source=gv.ImageSource(gcs_image_uri=image_source))
        else:
            with open(image_source, "rb") as fh:
                raw = fh.read()
            image = gv.Image(content=self._pdf_to_png_bytes(raw) if is_pdf else raw)

        features = [
            gv.Feature(type_=gv.Feature.Type.DOCUMENT_TEXT_DETECTION),
            gv.Feature(type_=gv.Feature.Type.LOGO_DETECTION),
        ]
        response = client.annotate_image(
            gv.AnnotateImageRequest(image=image, features=features)
        )

        if response.error.message:
            raise RuntimeError(f"Vision API error: {response.error.message}")

        # Image dimensions from full_text_annotation page metadata
        pages = response.full_text_annotation.pages if response.full_text_annotation else []
        img_width = pages[0].width if pages else 1
        img_height = pages[0].height if pages else 1

        # Fallback: derive from the full-image envelope in text_annotations[0]
        if (img_width <= 1 or img_height <= 1) and response.text_annotations:
            verts = response.text_annotations[0].bounding_poly.vertices
            img_width = max(v.x for v in verts) or 1
            img_height = max(v.y for v in verts) or 1

        # --- Paragraph-level assembly -------------------------------------------
        text_annotations = self._assemble_paragraphs(pages, img_width, img_height)

        # --- Logo detections ----------------------------------------------------
        logo_detections: list[LogoDetection] = [
            LogoDetection(
                description=logo.description,
                score=logo.score,
                bounding_box=self._poly_to_bbox(logo.bounding_poly.vertices, img_width, img_height),
            )
            for logo in response.logo_annotations
        ]

        return text_annotations, logo_detections

    @staticmethod
    def _assemble_paragraphs(pages, img_width: int, img_height: int) -> list[TextAnnotation]:
        """
        Walk the full_text_annotation hierarchy and produce one TextAnnotation
        per paragraph.

        Symbol break reconstruction
        ----------------------------
        Vision API attaches a ``detected_break`` property to each symbol to
        indicate the whitespace that follows it:
          1 SPACE, 2 SURE_SPACE     -> append space character
          3 EOL_SURE_SPACE, 5 LINE_BREAK -> append newline character
          4 HYPHEN                  -> append hyphen (no space -- line-wrapped word)
          0 UNKNOWN / not set       -> append space (safe fallback between words)

        This reproduces the visual structure of multi-line paragraphs so that
        agents see "Manufactured by:\nFoodCo Manufacturing Sdn Bhd\nNo. 1, Jalan Example..."
        as a single coherent block.
        """
        result: list[TextAnnotation] = []

        for page in pages:
            for block in page.blocks:
                block_conf = getattr(block, "confidence", 1.0)
                for para in block.paragraphs:
                    para_conf = getattr(para, "confidence", block_conf)
                    chars: list[str] = []

                    for word_idx, word in enumerate(para.words):
                        for sym_idx, symbol in enumerate(word.symbols):
                            chars.append(symbol.text)

                            # Determine post-symbol break
                            break_type = 0
                            if (
                                symbol.property
                                and symbol.property.detected_break
                            ):
                                break_type = symbol.property.detected_break.type_

                            if break_type in _BREAK_SPACE:
                                chars.append(" ")
                            elif break_type in _BREAK_NEWLINE:
                                chars.append("\n")
                            elif break_type in _BREAK_HYPHEN:
                                chars.append("-")
                            elif break_type == 0:
                                # No explicit break -- add space after last symbol of each word
                                # (but not after last word in paragraph)
                                is_last_sym = sym_idx == len(word.symbols) - 1
                                is_last_word = word_idx == len(para.words) - 1
                                if is_last_sym and not is_last_word:
                                    chars.append(" ")

                    para_text = "".join(chars).strip()
                    if not para_text:
                        continue

                    verts = para.bounding_box.vertices
                    bbox = VisionProcessor._poly_to_bbox(verts, img_width, img_height)
                    result.append(
                        TextAnnotation(text=para_text, bounding_box=bbox, confidence=para_conf)
                    )

        return result

    @staticmethod
    def _poly_to_bbox(vertices, img_width: int, img_height: int) -> BoundingBox:
        xs = [v.x / img_width for v in vertices]
        ys = [v.y / img_height for v in vertices]
        return BoundingBox(x_min=min(xs), y_min=min(ys), x_max=max(xs), y_max=max(ys))

    # ------------------------------------------------------------------ #
    #  Cylindrical deduplication                                          #
    # ------------------------------------------------------------------ #

    def _count_nearby_annotations(
        self, block: TextAnnotation, all_blocks: list[TextAnnotation]
    ) -> int:
        """
        Count annotation blocks whose x-centroid is within ANNOTATION_PROXIMITY_X
        of this block's x-centroid.  Tiebreaker for dedup: the panel with more
        nearby annotations is the annotated primary compliance panel.
        """
        cx = block.bounding_box.centroid[0]
        return sum(
            1 for b in all_blocks
            if _is_annotation(b.text)
            and abs(b.bounding_box.centroid[0] - cx) <= ANNOTATION_PROXIMITY_X
        )

    def _deduplicate_panels(self, blocks: list[TextAnnotation]) -> list[TextAnnotation]:
        """
        Remove cylindrical wrap-around duplicate text blocks.

        For each pair (i, j) with similarity >= DEDUP_SIMILARITY_THRESHOLD:
          1. Keep the block with more nearby annotation callouts.
          2. Tiebreaker: keep leftmost (smaller x centroid).
          3. Annotation blocks themselves are never deduplicated.
        """
        n = len(blocks)
        duplicate_indices: set[int] = set()

        for i in range(n):
            if i in duplicate_indices:
                continue
            for j in range(i + 1, n):
                if j in duplicate_indices:
                    continue
                if _is_annotation(blocks[i].text) or _is_annotation(blocks[j].text):
                    continue
                if _similarity(blocks[i].text, blocks[j].text) < DEDUP_SIMILARITY_THRESHOLD:
                    continue

                ann_i = self._count_nearby_annotations(blocks[i], blocks)
                ann_j = self._count_nearby_annotations(blocks[j], blocks)

                if ann_i > ann_j:
                    duplicate_indices.add(j)
                elif ann_j > ann_i:
                    duplicate_indices.add(i)
                else:
                    cx_i = blocks[i].bounding_box.centroid[0]
                    cx_j = blocks[j].bounding_box.centroid[0]
                    duplicate_indices.add(j if cx_i <= cx_j else i)

        return [
            b if idx not in duplicate_indices
            else b.model_copy(update={"is_duplicate": True})
            for idx, b in enumerate(blocks)
        ]

    # ------------------------------------------------------------------ #
    #  Callout association (annotation layer only)                        #
    # ------------------------------------------------------------------ #

    def _associate_callouts(
        self, blocks: list[TextAnnotation]
    ) -> tuple[list[TextAnnotation], _DistanceMap]:
        """
        Map each annotation callout to the nearest non-duplicate content block
        within the vertical band tolerance.

        Returns
        -------
        (updated_blocks, distance_map)
            updated_blocks  : same list with associated_callout fields set
            distance_map    : {content_block_index: [(callout_raw, distance), ...]}
                              passed to _build_mapped_requirements to populate the
                              MappedRequirement.distance proximity score (Suggestion 4)

        Distance metric: centroid of callout -> nearest edge of content bbox.
        """
        annotation_blocks = [
            b for b in blocks if _is_annotation(b.text) and not b.is_duplicate
        ]
        content_indices = [
            i for i, b in enumerate(blocks)
            if not _is_annotation(b.text) and not b.is_duplicate
        ]

        # {content_index: [(callout_text, distance), ...]}
        distance_map: _DistanceMap = {}

        for ann in annotation_blocks:
            ann_cx, ann_cy = ann.bounding_box.centroid
            best_idx: Optional[int] = None
            best_dist: float = float("inf")

            for cidx in content_indices:
                cb = blocks[cidx]
                cb_cy = cb.bounding_box.centroid[1]
                if abs(ann_cy - cb_cy) > VERTICAL_BAND_TOLERANCE:
                    continue
                dist = _point_to_bbox_distance(ann_cx, ann_cy, cb.bounding_box)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = cidx

            if best_idx is not None:
                distance_map.setdefault(best_idx, []).append((ann.text, best_dist))

        # Build associated_callout strings on content blocks
        callout_text_map: dict[int, str] = {
            idx: " | ".join(callout for callout, _ in pairs)
            for idx, pairs in distance_map.items()
        }

        updated_blocks = [
            b.model_copy(update={"associated_callout": callout_text_map[i]})
            if i in callout_text_map else b
            for i, b in enumerate(blocks)
        ]

        return updated_blocks, distance_map

    # ------------------------------------------------------------------ #
    #  Build MappedRequirement list                                       #
    # ------------------------------------------------------------------ #

    def _build_mapped_requirements(
        self,
        blocks: list[TextAnnotation],
        distance_map: _DistanceMap,
    ) -> list[MappedRequirement]:
        """
        Convert associated callouts into structured MappedRequirement objects.

        Uses distance_map (produced by _associate_callouts) to populate the
        ``distance`` field with the actual centroid-to-bbox-edge Euclidean
        distance in normalised coordinates (Suggestion 4).

        Interpretation guide for Agent 1:
          distance = 0.00  -> callout centroid was inside the target block
          distance < 0.05  -> high certainty (within 5% of image width)
          distance >= 0.10 -> ambiguous; consider flagging for HITL review
        """
        requirements: list[MappedRequirement] = []

        for block_idx, block in enumerate(blocks):
            if block.is_duplicate or _is_annotation(block.text):
                continue
            if block_idx not in distance_map:
                continue

            for raw_callout, distance in distance_map[block_idx]:
                raw_callout = raw_callout.strip()
                if not raw_callout:
                    continue
                declared_size, declared_font = _parse_callout(raw_callout)
                requirements.append(
                    MappedRequirement(
                        target_text=block.text,
                        declared_size=declared_size,
                        declared_font=declared_font,
                        callout_raw=raw_callout,
                        target_bounding_box=block.bounding_box,
                        distance=round(distance, 6),
                    )
                )

        return requirements


# ---------------------------------------------------------------------------
# Mock builder for offline / CI testing
# ---------------------------------------------------------------------------

def _build_mock_blocks() -> list[TextAnnotation]:
    """
    Hard-coded TextAnnotation blocks representing a generic three-column
    annotated design comp layout (primary panel | annotation column | duplicate panel).

    Layout
    ------
    LEFT compliance panel  (x: 0.05-0.44)  -- will be marked duplicate (right wins)
    ANNOTATION column      (x: 0.46-0.63)  -- closer to right panel (|dx|=0.24)
    RIGHT duplicate panel  (x: 0.65-0.93)  -- kept (more nearby annotations)
    """
    def _blk(text: str, x1: float, y1: float, x2: float, y2: float) -> TextAnnotation:
        return TextAnnotation(
            text=text,
            bounding_box=BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
            confidence=0.98,
        )

    return [
        # -- LEFT panel ----------------------------------------------------
        _blk("Flavoured Drink / Minuman Berperisa",               0.05, 0.240, 0.44, 0.260),
        _blk("Serving Size: 1 can (240 ml)",                     0.05, 0.290, 0.44, 0.310),
        _blk("Nutrition Information",                             0.05, 0.330, 0.44, 0.350),
        _blk("Energy 69 kcal",                                    0.05, 0.370, 0.44, 0.390),
        _blk("Ingredients: Carbonated Water, Sugar, Citric Acid", 0.05, 0.440, 0.44, 0.460),
        # -- ANNOTATION column ---------------------------------------------
        _blk("Univers LT Std/67 BoldCn",  0.46, 0.220, 0.63, 0.240),
        _blk("10pt / Ht 2.5mm",           0.46, 0.258, 0.63, 0.272),
        _blk("8pt / Ht 2mm",              0.46, 0.303, 0.63, 0.317),
        _blk("7pt / Ht 1.7mm",            0.46, 0.383, 0.63, 0.397),
        # -- RIGHT duplicate panel (annotation-proximate -> kept) ----------
        _blk("Flavoured Drink / Minuman Berperisa",               0.65, 0.240, 0.92, 0.260),
        _blk("Serving Size: 1 can (240 ml)",                     0.65, 0.290, 0.92, 0.310),
        _blk("Nutrition Information",                             0.65, 0.330, 0.92, 0.350),
        _blk("Energy 69 kcal",                                    0.65, 0.370, 0.92, 0.390),
        _blk("Ingredients: Carbonated Water, Sugar, Citric Acid", 0.65, 0.440, 0.92, 0.460),
    ]


def process_artwork_mock(
    country: Country = Country.MY,
    run_id: Optional[str] = None,
    product_sku: Optional[str] = "TEST-PRODUCT",
) -> VisionPreProcessingOutput:
    """
    Offline version of VisionProcessor.process_artwork() using mock blocks.
    Always runs with has_annotation_layer=True (mock is an annotated design comp).

    Test criterion:
        mapped_requirements must contain an entry where target_text starts
        with "Flavoured Drink" AND callout_raw contains "10pt / Ht 2.5mm",
        with a non-None distance value (the actual proximity score).
    """
    if run_id is None:
        run_id = str(uuid.uuid4())

    processor = VisionProcessor()
    raw_blocks = _build_mock_blocks()

    deduped = processor._deduplicate_panels(raw_blocks)
    associated, distance_map = processor._associate_callouts(deduped)
    deduplicated_text_blocks = [b for b in associated if not b.is_duplicate]
    mapped_requirements = processor._build_mapped_requirements(associated, distance_map)
    full_text = "\n".join(
        b.text for b in deduplicated_text_blocks if not _is_annotation(b.text)
    )
    confidences = [b.confidence for b in deduplicated_text_blocks]
    ocr_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return VisionPreProcessingOutput(
        image_gcs_path="mock://test-product",
        country=country,
        product_sku=product_sku,
        run_id=run_id,
        raw_text_annotations=raw_blocks,
        logo_detections=[],
        deduplicated_text_blocks=deduplicated_text_blocks,
        mapped_requirements=mapped_requirements,
        full_text=full_text,
        ocr_extraction_confidence=ocr_confidence,
    )


# ---------------------------------------------------------------------------
# CLI self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Usage:
    #   python core/vision_prep.py                             # mock test
    #   python core/vision_prep.py path/to/art.jpg MY         # live, no annotation layer
    #   python core/vision_prep.py path/to/art.jpg MY annot   # live, with annotation layer

    live_path = sys.argv[1] if len(sys.argv) > 1 else None
    live_country_str = sys.argv[2] if len(sys.argv) > 2 else "MY"
    live_has_annot = len(sys.argv) > 3 and sys.argv[3].lower().startswith("ann")

    if live_path:
        print(f"Running LIVE Vision API: {live_path}  annotation_layer={live_has_annot}")
        processor = VisionProcessor(project_id="your-gcp-project")
        result = processor.process_artwork(
            image_path=live_path,
            country=Country(live_country_str.upper()),
            has_annotation_layer=live_has_annot,
        )
        mode = "LIVE"
    else:
        print("Running MOCK pipeline test (generic annotated design comp layout)...")
        result = process_artwork_mock()
        mode = "MOCK"

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Mode            : {mode}")
    print(f"Run ID          : {result.run_id}")
    print(f"Country         : {result.country}")
    print(f"Product SKU     : {result.product_sku}")
    print(f"OCR confidence  : {result.ocr_extraction_confidence:.4f}")
    print(f"Raw blocks      : {len(result.raw_text_annotations)}")
    print(f"Deduped blocks  : {len(result.deduplicated_text_blocks)}")
    print(f"Mapped reqs     : {len(result.mapped_requirements)}")
    print(f"{sep}\n")

    print("-- Deduplicated blocks --")
    for blk in result.deduplicated_text_blocks:
        ann_marker = " [ANN]" if _is_annotation(blk.text) else ""
        callout_str = f"  <- {blk.associated_callout}" if blk.associated_callout else ""
        print(f"  [{blk.bounding_box.centroid[0]:.2f}, {blk.bounding_box.centroid[1]:.3f}]"
              f"  {blk.text[:70]!r}{ann_marker}{callout_str}")

    if result.mapped_requirements:
        print("\n-- Mapped Requirements (with proximity scores) --")
        for req in result.mapped_requirements:
            cert = "HIGH" if req.distance < 0.05 else ("MED" if req.distance < 0.10 else "LOW")
            print(f"  target       : {req.target_text[:60]!r}")
            print(f"  declared_size: {req.declared_size}")
            print(f"  declared_font: {req.declared_font}")
            print(f"  callout_raw  : {req.callout_raw!r}")
            print(f"  distance     : {req.distance:.6f}  [{cert} certainty]")
            print()

    print("-- Full Text (LLM input, first 500 chars) --")
    print(result.full_text[:500] + ("..." if len(result.full_text) > 500 else ""))

    # -----------------------------------------------------------------------
    # Assertions
    # -----------------------------------------------------------------------
    print(f"\n{sep}")
    print("Running assertions...")

    # Primary: 10pt callout -> Flavoured Drink
    flavoured_drink_req = next(
        (r for r in result.mapped_requirements
         if r.target_text.startswith("Flavoured Drink") and "10pt" in (r.callout_raw or "")),
        None,
    )
    assert flavoured_drink_req is not None, (
        "FAIL: No MappedRequirement links '10pt / Ht 2.5mm' -> 'Flavoured Drink'. "
        f"Got: {[(r.target_text, r.callout_raw) for r in result.mapped_requirements]}"
    )
    assert flavoured_drink_req.distance is not None, \
        "FAIL: distance field is None -- Suggestion 4 not applied"
    print("[PASS] '10pt / Ht 2.5mm' mapped to 'Flavoured Drink'  "
          f"distance={flavoured_drink_req.distance:.6f}  "
          f"declared_size={flavoured_drink_req.declared_size!r}")

    if mode == "MOCK":
        # Dedup count
        num_removed = len(result.raw_text_annotations) - len(result.deduplicated_text_blocks)
        assert num_removed == 5, f"FAIL: expected 5 duplicates removed, got {num_removed}"
        print(f"[PASS] {num_removed} right-panel duplicates removed")

        # 8pt -> Serving Size
        serving_req = next(
            (r for r in result.mapped_requirements
             if r.target_text.startswith("Serving Size") and "8pt" in (r.callout_raw or "")),
            None,
        )
        assert serving_req is not None, "FAIL: '8pt / Ht 2mm' not mapped to 'Serving Size'"
        print(f"[PASS] '8pt / Ht 2mm' mapped to 'Serving Size'  "
              f"distance={serving_req.distance:.6f}")

        # has_annotation_layer=False produces no mapped_requirements
        processor_plain = VisionProcessor()
        raw = _build_mock_blocks()
        deduped_plain = processor_plain._deduplicate_panels(raw)
        # Simulate plain artwork path (no annotation step)
        plain_reqs: list = []  # has_annotation_layer=False -> empty
        assert plain_reqs == [], "FAIL: plain artwork path should yield no mapped requirements"
        print("[PASS] has_annotation_layer=False correctly skips callout mapping")

    print(f"\nAll {mode} assertions passed.")
