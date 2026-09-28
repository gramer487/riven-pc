"""
OCR engine initialization and normalization.

Provides a unified interface over PaddleOCR, RapidOCR, and EasyOCR.
Ported from run_ocr.py — tries engines in order: PaddleOCR v5 → RapidOCR → EasyOCR.
All engines return the same format: [(bbox, text, confidence), ...]
"""

import io
import json
import logging
import os
import importlib.metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

# Model names for PaddleOCR
PADDLE_DETECTION_MODEL_NAME = "PP-OCRv5_mobile_det"
PADDLE_RECOGNITION_MODEL_NAME = "PP-OCRv5_mobile_rec"

# Max dimension before OCR — larger images get downscaled
MAX_OCR_DIMENSION = 900

# Project root for models directory
_PROJECT_DIR = Path(__file__).parent.parent
_MODELS_DIR = _PROJECT_DIR / "models"


# ── Normalization ─────────────────────────────────────────────────────────────────

def _coerce_sequence(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        converted = tolist()
        if isinstance(converted, list):
            return converted
        if isinstance(converted, tuple):
            return list(converted)
        return [converted]
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        return list(value)
    return [value]


def _extract_paddle_payload(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict):
        payload = result.get("res", result)
        return payload if isinstance(payload, dict) else {}

    json_payload = getattr(result, "json", None)
    if isinstance(json_payload, str):
        try:
            parsed = json.loads(json_payload)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            payload = parsed.get("res", parsed)
            return payload if isinstance(payload, dict) else {}
    elif isinstance(json_payload, dict):
        payload = json_payload.get("res", json_payload)
        return payload if isinstance(payload, dict) else {}

    res_payload = getattr(result, "res", None)
    if isinstance(res_payload, dict):
        return res_payload

    return {}


def normalize_ocr_results(raw_results: Any) -> List[Tuple[Any, str, float]]:
    """Convert any OCR engine output to [(bbox, text, confidence), ...]."""
    if not raw_results:
        return []

    json_payload = getattr(raw_results, "to_json", None)
    if callable(json_payload):
        try:
            raw_results = json.loads(json_payload())
        except Exception:
            pass

    if isinstance(raw_results, list):
        # RapidOCR format: list of dicts with 'box', 'txt', 'score'
        rapidocr_like = []
        for item in raw_results:
            if (
                isinstance(item, dict)
                and isinstance(item.get("txt"), str)
                and "box" in item
            ):
                rapidocr_like.append(
                    (item["box"], item["txt"], float(item.get("score", 0.0)))
                )
            else:
                rapidocr_like = []
                break
        if rapidocr_like:
            return rapidocr_like

        # EasyOCR format: list of (bbox, text, confidence)
        easyocr_like = []
        for item in raw_results:
            if (
                isinstance(item, (list, tuple))
                and len(item) >= 3
                and isinstance(item[1], str)
            ):
                easyocr_like.append((item[0], item[1], float(item[2])))
            else:
                easyocr_like = []
                break
        if easyocr_like:
            return easyocr_like

        # Legacy nested format
        legacy_rows = raw_results
        if (
            len(raw_results) == 1
            and isinstance(raw_results[0], list)
            and raw_results[0]
            and isinstance(raw_results[0][0], (list, tuple))
        ):
            legacy_rows = raw_results[0]

        legacy_results: List[Tuple[Any, str, float]] = []
        for item in legacy_rows:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            bbox = item[0]
            text_score = item[1]
            if (
                isinstance(text_score, (list, tuple))
                and len(text_score) >= 2
                and isinstance(text_score[0], str)
            ):
                legacy_results.append((bbox, text_score[0], float(text_score[1])))
        if legacy_results:
            return legacy_results

    # PaddleOCR dict format
    normalized: List[Tuple[Any, str, float]] = []
    page_results = raw_results if isinstance(raw_results, list) else [raw_results]
    for page_result in page_results:
        payload = _extract_paddle_payload(page_result)
        if not payload:
            continue

        texts = _coerce_sequence(payload.get("rec_texts"))
        scores = _coerce_sequence(payload.get("rec_scores"))
        boxes = _coerce_sequence(payload.get("rec_polys")) or _coerce_sequence(payload.get("dt_polys"))

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                continue
            score = scores[index] if index < len(scores) else 0.0
            bbox = boxes[index] if index < len(boxes) else None
            normalized.append((bbox, text, float(score)))

    return normalized


# ── Reader wrappers ───────────────────────────────────────────────────────────────

class PaddleOCRReader:
    """Wrapper for paddleocr.PaddleOCR — normalizes output format."""
    def __init__(self, engine: Any):
        self._engine = engine

    def readtext(self, image_path: str):
        if hasattr(self._engine, "predict"):
            raw_results = self._engine.predict(image_path)
            return normalize_ocr_results(raw_results)
        if hasattr(self._engine, "ocr"):
            raw_results = self._engine.ocr(image_path, cls=False)
            return normalize_ocr_results(raw_results)
        raise RuntimeError("Unsupported PaddleOCR engine: missing predict()/ocr()")


class RapidOCRReader:
    """Wrapper for rapidocr 2.x/3.x RapidOCR — normalizes output format."""
    def __init__(self, engine: Any):
        self._engine = engine

    def readtext(self, image_path: str):
        raw_results = self._engine(image_path)
        if isinstance(raw_results, tuple) and raw_results:
            raw_results = raw_results[0]
        # 3.x returns a RapidOCROutput object with boxes/txts/scores attrs
        # (2.x returned a list of [box, txt, score]); convert to the list
        # of dicts that normalize_ocr_results' rapidocr branch expects.
        boxes = getattr(raw_results, "boxes", None)
        txts = getattr(raw_results, "txts", None)
        if boxes is not None and txts is not None:
            scores = getattr(raw_results, "scores", None) or [0.0] * len(txts)
            raw_results = [
                {
                    "box": box.tolist() if hasattr(box, "tolist") else box,
                    "txt": txt,
                    "score": score,
                }
                for box, txt, score in zip(boxes, txts, scores)
            ]
        return normalize_ocr_results(raw_results)


# ── Engine construction ───────────────────────────────────────────────────────────

def build_reader(models_dir: Optional[Path] = None):
    """Build an OCR reader, trying engines in priority order.

    Priority: PaddleOCR v5 → RapidOCR → EasyOCR

    Returns a reader object with a .readtext(image_path) method that
    returns [(bbox, text, confidence), ...].
    """
    models_dir = models_dir or _MODELS_DIR
    models_dir.mkdir(exist_ok=True)
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(models_dir / "paddlex_cache"))
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    # 1. Try RapidOCR first (fast, ONNX-based, already installed).
    #    rapidocr 3.x ships as package `rapidocr`; 2.x used `rapidocr_onnxruntime`.
    rapidocr_imported = False
    for module_name in ("rapidocr", "rapidocr_onnxruntime"):
        try:
            mod = importlib.import_module(module_name)
            rapidocr_imported = True
        except ImportError:
            continue
        try:
            engine = mod.RapidOCR()
            logger.info("OCR engine: RapidOCR (ONNX, %s)", module_name)
            return RapidOCRReader(engine)
        except Exception:
            logger.exception("RapidOCR backend failed during initialization.")
    if not rapidocr_imported:
        logger.info("RapidOCR is not installed; trying PaddleOCR.")

    # 2. Try PaddleOCR (heavier but more accurate)
    try:
        _patch_paddlex_deps()
    except Exception:
        logger.exception("Failed to patch PaddleX dependency aliases.")

    try:
        from paddleocr import PaddleOCR
    except ImportError:
        logger.info("PaddleOCR is not installed; trying EasyOCR.")
    else:
        try:
            engine = PaddleOCR(
                text_detection_model_name=PADDLE_DETECTION_MODEL_NAME,
                text_recognition_model_name=PADDLE_RECOGNITION_MODEL_NAME,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
            )
            logger.info("OCR engine: PaddleOCR v5")
            return PaddleOCRReader(engine)
        except Exception:
            logger.exception("PaddleOCR initialization failed; trying EasyOCR.")

    # 3. Fall back to EasyOCR
    try:
        import easyocr
    except ImportError:
        raise RuntimeError(
            "No OCR engine available. Install one of: rapidocr, paddleocr, easyocr."
        )

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    logger.info("OCR engine: EasyOCR (fallback)")

    # EasyOCR returns [(bbox, text, confidence), ...] natively
    class EasyOCRReader:
        def __init__(self, engine):
            self._engine = engine
        def readtext(self, image_path):
            return self._engine.readtext(image_path)

    return EasyOCRReader(reader)


def _patch_paddlex_deps():
    """Patch PaddleX dependency checks to use opencv-headless instead of contrib."""
    try:
        original_version = importlib.metadata.version
        package_not_found = importlib.metadata.PackageNotFoundError
        use_headless_alias = False

        try:
            original_version("opencv-contrib-python")
        except package_not_found:
            use_headless_alias = True

        if not use_headless_alias:
            return

        def _version(name: str) -> str:
            if name == "opencv-contrib-python":
                try:
                    return original_version("opencv-contrib-python-headless")
                except package_not_found:
                    pass
            return original_version(name)

        importlib.metadata.version = _version

        import paddlex.utils.deps as paddlex_deps
        extras = getattr(paddlex_deps, "EXTRAS", {})
        if isinstance(extras, dict):
            for deps in extras.values():
                if not isinstance(deps, dict):
                    continue
                if "opencv-contrib-python" in deps:
                    deps["opencv-contrib-python-headless"] = [
                        "opencv-contrib-python-headless==4.10.0.84"
                    ]
                    del deps["opencv-contrib-python"]

        cache_clear = getattr(getattr(paddlex_deps, "is_extra_available", None), "cache_clear", None)
        if callable(cache_clear):
            cache_clear()
    except Exception:
        pass  # patching is best-effort, don't block engine init


# ── Image resizing ────────────────────────────────────────────────────────────────

def resize_image_for_ocr(image_bytes: bytes, max_dimension: int = MAX_OCR_DIMENSION) -> bytes:
    """Downscale large images to max_dimension for OCR speed. Small images pass through."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            largest_side = max(width, height)
            if largest_side <= max_dimension:
                return image_bytes

            scale = max_dimension / float(largest_side)
            new_size = (int(round(width * scale)), int(round(height * scale)))
            try:
                resample_filter = Image.Resampling.LANCZOS
            except AttributeError:
                resample_filter = Image.LANCZOS

            resized = img.convert("RGB").resize(new_size, resample=resample_filter)
            buffer = io.BytesIO()
            resized.save(buffer, format="PNG")
            logger.info(
                "Resized image from %dx%d to %dx%d for OCR",
                width, height, new_size[0], new_size[1],
            )
            return buffer.getvalue()
    except Exception:
        logger.exception("Failed to resize image for OCR; using original bytes.")
        return image_bytes
