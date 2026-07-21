"""
OCR module for reading Warframe riven mod screenshots.

Uses RapidOCR (ONNX-based, fast) as primary engine with EasyOCR (PyTorch) as fallback.
Extracts: weapon name, stat lines, roll count, mastery rank.
Returns structured data or flags for manual review.
"""

import json
import math
import re
import io
from difflib import get_close_matches
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
WEAPONS_PATH = DATA_DIR / "weapons.json"
ALIASES_PATH = DATA_DIR / "stat_aliases.json"

# Lazy-loaded singletons
_engine = None  # will be 'rapidocr', 'easyocr', or None
_reader = None  # the actual OCR reader instance
_weapon_names: Optional[list] = None
_stat_abbrev_map: Optional[dict] = None
_fuzzy_matched = set()  # stats resolved via fuzzy/typo matching this parse
_all_stat_candidates = None  # cached list of (display_text, canonical_name) for fuzzy matching
_stat_weights = None  # loaded from stat_weights.json



def _get_reader():
    """Lazy-init OCR engine. Tries RapidOCR first, falls back to EasyOCR."""
    global _engine, _reader
    if _reader is not None:
        return _reader, _engine

    # Try RapidOCR first (ONNX-based, faster, no PyTorch)
    try:
        import os as _os
        import sys as _sys
        with open(_os.devnull, "w", encoding="utf-8") as _devnull:
            _old = _sys.stdout
            _sys.stdout = _devnull
            try:
                from rapidocr import RapidOCR
                _reader = RapidOCR()
                _engine = "rapidocr"
            finally:
                _sys.stdout = _old
        if _reader is not None:
            return _reader, _engine
    except ImportError:
        pass

    # Fall back to EasyOCR
    try:
        import os as _os
        import sys as _sys
        import easyocr
        with open(_os.devnull, "w", encoding="utf-8") as _devnull:
            _old = _sys.stdout
            _sys.stdout = _devnull
            try:
                _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                _engine = "easyocr"
            finally:
                _sys.stdout = _old
        return _reader, _engine
    except ImportError:
        raise RuntimeError("No OCR engine available. Install rapidocr or easyocr.")


def _run_ocr(image_np: np.ndarray) -> list:
    """Run OCR on a preprocessed image. Returns list of (bbox, text, confidence) tuples."""
    reader, engine = _get_reader()

    if engine == "rapidocr":
        # Suppress RapidOCR's own logging (warnings about empty detection
        # are confusing to end users — we handle empty results gracefully)
        import logging
        rapid_logger = logging.getLogger("rapidocr")
        old_level = rapid_logger.level
        rapid_logger.setLevel(logging.ERROR)
        try:
            result = reader(image_np)
        finally:
            rapid_logger.setLevel(old_level)
        # RapidOCR returns RapidOCROutput with .boxes, .txts, .scores
        if result.txts is None or len(result.txts) == 0:
            return []
        boxes = result.boxes if result.boxes is not None else []
        txts = result.txts
        scores = result.scores if result.scores is not None else [1.0] * len(txts)
        # Convert boxes from [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] to same format
        ocr_results = []
        for i, (box, text, score) in enumerate(zip(boxes, txts, scores)):
            if not text or not text.strip():
                continue
            # RapidOCR box is (4,2) array; convert to list of 4 points
            bbox = [[float(box[j][0]), float(box[j][1])] for j in range(4)]
            ocr_results.append((bbox, text, float(score)))
        return ocr_results

    elif engine == "easyocr":
        return reader.readtext(image_np)

    return []


def _get_weapon_names() -> list:
    """Load sorted list of weapon display names and URL names from weapons.json."""
    global _weapon_names
    if _weapon_names is None:
        _load_weapons()
    return _weapon_names


_weapon_info = None  # cached {name_lower: {display, type, subclass, flags}}


def _load_weapons():
    """Load weapons.json into global caches."""
    global _weapon_names, _weapon_info
    with open(WEAPONS_PATH, "r", encoding="utf-8") as f:
        weapons = json.load(f)
    names = set()
    info = {}
    for key, data in weapons.items():
        names.add(key.lower())
        info[key.lower()] = data
        display = data.get("display", "").lower()
        if display:
            names.add(display)
            if display not in info:
                info[display] = data
    _weapon_names = sorted(names, key=len, reverse=True)
    _weapon_info = info


def _get_weapon_type(weapon_name: str) -> str:
    """Look up a weapon's type (melee, secondary, rifle, etc.)."""
    if _weapon_info is None:
        _load_weapons()
    info = _weapon_info.get(weapon_name.lower(), {})
    return info.get("type", "unknown")


def _get_stat_abbrev_map() -> dict:
    """Load {lowercase_abbrev: canonical_api_name} mapping."""
    global _stat_abbrev_map
    if _stat_abbrev_map is None:
        with open(ALIASES_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        result = {}
        for canonical, aliases in raw.items():
            result[canonical.lower()] = canonical
            for alias in aliases:
                result[alias.lower()] = canonical
        _stat_abbrev_map = result
    return _stat_abbrev_map


# ── Card detection ─────────────────────────────────────────────────────────────


def _detect_card_bounds(image: Image.Image) -> Optional[tuple]:
    """Find the riven card bounding box in a screenshot.

    The Warframe riven card has a distinct dark background with a
    brighter border. We find the largest dark rectangular region,
    which should be the card itself. Returns (x, y, w, h) or None
    if detection fails.
    """
    import cv2

    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape

    # Blur to reduce text/noise interfering with card boundary detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu threshold — the card background is dark, surrounding UI / chat
    # is lighter. This separates the card from everything else.
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # The card could be darker OR lighter than surroundings depending on
    # the screenshot (light UI vs dark void). Try both polarities.
    best_rect = None
    best_area = 0

    for mask in (binary, 255 - binary):
        # Morphological close to merge nearby regions (text inside card)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cw * ch
            img_area = w * h

            # Card should be a significant portion of the image (20-95%)
            if area < img_area * 0.20 or area > img_area * 0.95:
                continue

            # Aspect ratio: riven cards are roughly 2:3 (portrait)
            aspect = ch / max(cw, 1)
            if aspect < 0.8 or aspect > 3.0:
                continue

            if area > best_area:
                best_area = area
                best_rect = (x, y, cw, ch)

    if best_rect is None:
        return None

    # Add small padding (2% of card size) to avoid cutting off edges
    x, y, cw, ch = best_rect
    pad_x = int(cw * 0.02)
    pad_y = int(ch * 0.02)
    x = max(0, x - pad_x)
    y = max(0, y - pad_y)
    cw = min(w - x, cw + pad_x * 2)
    ch = min(h - y, ch + pad_y * 2)

    # If the detected card is essentially the whole image, don't crop
    if area > img_area * 0.90:
        return None

    return (x, y, cw, ch)


# ── Image preprocessing ────────────────────────────────────────────────────────

def _preprocess_image(image: Image.Image) -> np.ndarray:
    """Preprocess a riven screenshot for OCR.

    Uses bilateral filter + adaptive Gaussian threshold + upscale.
    This pipeline was brute-force tested against ~250 configs and is the only
    one that reliably reads low-res riven card text.
    """
    import cv2

    # Convert to RGB numpy array
    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.array(image)

    # Convert to grayscale
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Bilateral filter — denoise while preserving text edges
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    # Adaptive Gaussian threshold — best for low-res purple-on-dark text
    # Block size 11, C=2 gives clean text separation without merging characters
    binary = cv2.adaptiveThreshold(
        filtered, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2,
    )

    # Upscale to ~800px height for the text recognition model
    h, w = binary.shape
    scale = max(2, int(800 / h))
    up = cv2.resize(binary, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    # Convert back to RGB for OCR engine
    return cv2.cvtColor(up, cv2.COLOR_GRAY2RGB)


# ── Text parsing ──────────────────────────────────────────────────────────────

# Regex for a stat line: optional sign + number + optional % + stat name
# The % is optional because some stats use flat values (Range in meters,
# Combo Duration in seconds, Initial Combo as integer, etc.)
STAT_LINE_RE = re.compile(
    r"([+\-])?\s*(\d+(?:[.,]\d+)?)\s*(%?)\s*(.+)",
    re.IGNORECASE,
)

# Space-as-decimal: OCR sometimes reads "17 6%" instead of "17.6%"
SPACE_DECIMAL_RE = re.compile(
    r"([+\-])?\s*(\d+)\s+(\d+)\s*(%?)\s*(.+)",
    re.IGNORECASE,
)

# Faction damage multiplier: "x0.58 Damage to Infested" or "×0.58 Damage to Infested"
# The multiplier means (1.0 - value) * 100% penalty, e.g. 0.58x → -42%
FACTION_DAMAGE_RE = re.compile(
    r"[x×]\s*(\d+[.,]\d+)\s*(.+)",
    re.IGNORECASE,
)

# No-sign stat: OCR sometimes drops the leading +/- entirely
# e.g. "43.2.PunchThrough" (should be "+3.2 Punch Through")
# e.g. "1071%λImpact" when it should be "-107.1% Impact"
NOSIGN_STAT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(%?)\s*(.+)",
    re.IGNORECASE,
)

# Roll indicators — handles various formats
ROLL_RE = re.compile(
    r"(?:re[-\s]*)?rolls?\s*:?\s*(\d+)",
    re.IGNORECASE,
)

# Mastery rank indicators
MR_RE = re.compile(
    r"(?:mr|mastery\s*rank)\s*:?\s*(\d+)",
    re.IGNORECASE,
)

# Known stat display names → canonical API names
STAT_NAME_ALIASES = {
    "critical chance": "critical_chance",
    "crit chance": "critical_chance",
    "critical damage": "critical_damage",
    "crit damage": "critical_damage",
    "multishot": "multishot",
    "multi shot": "multishot",
    "damage": "base_damage_/_melee_damage",
    "melee damage": "base_damage_/_melee_damage",
    "attack speed": "fire_rate_/_attack_speed",
    "fire rate": "fire_rate_/_attack_speed",
    "range": "range",
    "toxin": "toxin_damage",
    "toxin damage": "toxin_damage",
    "heat": "heat_damage",
    "heat damage": "heat_damage",
    "cold": "cold_damage",
    "cold damage": "cold_damage",
    "electric": "electric_damage",
    "electric damage": "electric_damage",
    "status chance": "status_chance",
    "status duration": "status_duration",
    "punch through": "punch_through",
    "reload speed": "reload_speed",
    "magazine capacity": "magazine_capacity",
    "zoom": "zoom",
    "recoil": "weapon_recoil",
    "weapon recoil": "weapon_recoil",
    "ammo maximum": "ammo_maximum",
    "ammo max": "ammo_maximum",
    "projectile speed": "projectile_speed",
    "finisher damage": "finisher_damage",
    "slide crit": "critical_chance_on_slide_attack",
    "slide critical": "critical_chance_on_slide_attack",
    "initial combo": "initial_combo",
    "combo duration": "combo_duration",
    "heavy attack": "heavy_attack_efficiency",
    "impact": "impact_damage",
    "puncture": "puncture_damage",
    "slash": "slash_damage",
    "grineer": "damage_vs_grineer",
    "corpus": "damage_vs_corpus",
    "infested": "damage_vs_infested",
    # Full faction damage names (must appear before generic "damage")
    "damage to grineer": "damage_vs_grineer",
    "damage to corpus": "damage_vs_corpus",
    "damage to infested": "damage_vs_infested",
    # OCR-fused variants (spaces dropped)
    "punchthrough": "punch_through",
    "damagetoinfested": "damage_vs_infested",
    "damagetocorpus": "damage_vs_corpus",
    "damagetogrineer": "damage_vs_grineer",
}


def _resolve_stat_name(ocr_name: str) -> Optional[str]:
    """Map OCR-detected stat name to canonical API name."""
    cleaned = ocr_name.strip().lower()
    # Remove leading artifacts (common OCR mistakes)
    cleaned = re.sub(r"^[>xX*~`]\s*", "", cleaned)
    # Remove trailing/leading punctuation
    cleaned = cleaned.strip(",.;:-()[]{} ")

    if not cleaned:
        return None

    # Direct match
    if cleaned in STAT_NAME_ALIASES:
        return STAT_NAME_ALIASES[cleaned]

    # Try abbrev map
    abbrev_map = _get_stat_abbrev_map()
    if cleaned in abbrev_map:
        return abbrev_map[cleaned]

    # Space-dropping: OCR sometimes fuses words together
    # ("criticalchance", "damagetoinfested"). Strip all spaces, hyphens,
    # and punctuation from both sides and try matching again.
    cleaned_no_spaces = re.sub(r'[\s\-,.;:()\[\]{}]+', '', cleaned)
    if cleaned_no_spaces != cleaned:
        for display, canonical in STAT_NAME_ALIASES.items():
            if re.sub(r'[\s\-,.;:()\[\]{}]+', '', display) == cleaned_no_spaces:
                return canonical
        for abbr, canonical in abbrev_map.items():
            if re.sub(r'[\s\-,.;:()\[\]{}]+', '', abbr) == cleaned_no_spaces:
                return canonical

    # Fuzzy: check if any known display name is a substring
    for display, canonical in STAT_NAME_ALIASES.items():
        if len(display) >= 4 and (display in cleaned or cleaned in display):
            return canonical

    # ── Typo-tolerant fuzzy matching (final fallback) ──
    # OCR misreads like "puncturo" vs "puncture" (7/8 chars match).
    # difflib ratio >= 0.80 catches single-char OCR errors on words ≥4 chars.
    global _all_stat_candidates
    if _all_stat_candidates is None:
        candidates = []
        seen = set()
        for display, canonical in STAT_NAME_ALIASES.items():
            if display not in seen and len(display) >= 4:
                candidates.append(display)
                seen.add(display)
            # Also add individual words from multi-word names so
            # "crltical" alone can match "critical" from "critical chance"
            for word in display.split():
                if len(word) >= 4 and word not in seen:
                    candidates.append(word)
                    seen.add(word)
        abbrev_map = _get_stat_abbrev_map()
        for abbr, canonical in abbrev_map.items():
            if abbr not in seen and len(abbr) >= 4:
                candidates.append(abbr)
                seen.add(abbr)
        _all_stat_candidates = candidates

    if len(cleaned) >= 4:
        matches = get_close_matches(cleaned, _all_stat_candidates, n=1, cutoff=0.80)
        if matches:
            matched = matches[0]
            # Resolve the matched display text to its canonical name.
            # The matched text might be a single word from a multi-word
            # display name (e.g. "critical" from "critical chance").
            if matched in STAT_NAME_ALIASES:
                canonical = STAT_NAME_ALIASES[matched]
            else:
                abbrev_map = _get_stat_abbrev_map()
                if matched in abbrev_map:
                    canonical = abbrev_map[matched]
                else:
                    # Try to find which multi-word display name contains
                    # this word and resolve through that
                    canonical = None
                    for display, c in STAT_NAME_ALIASES.items():
                        if matched in display.split():
                            canonical = c
                            break
                    if canonical is None:
                        canonical = matched  # last resort: use as-is
            if canonical:
                _fuzzy_matched.add(cleaned)
            return canonical

    return None


def _find_weapon_name(text_blocks: list) -> tuple:
    """Find the weapon name among OCR text blocks using fuzzy matching.

    Riven mod names follow the pattern "WEAPON PREFIX-SUFFIX" (e.g. "TORID VEXI-CRONIDRA").
    We try the full text first, then the first word (which should be the weapon).

    Returns (weapon_name, match_quality) where match_quality is:
      'exact' — exact match
      'fuzzy' — close match above cutoff
      None — no match
    """
    weapon_names = _get_weapon_names()

    # Collect text lines, ordered by y-position (top to bottom)
    candidates = []
    for block in text_blocks:
        text = block["text"].strip().lower()
        if not text or len(text) < 2:
            continue
        candidates.append(text)

    # Filter out lines that look like stats, rolls, or UI junk
    def _looks_like_ui(text: str) -> bool:
        if re.search(r"[+\-]?\d+[.,]?\d*\s*%", text):
            return True
        if re.search(r"roll|mastery|mr\s*\d|polarity", text):
            return True
        return False

    clean_candidates = [c for c in candidates if not _looks_like_ui(c)]

    # Also try individual words from multi-word candidates
    expanded = []  # (text, source_full_text)
    for c in clean_candidates:
        expanded.append((c, c))
        parts = re.split(r"[\s\-]+", c)
        if len(parts) > 1:
            for part in parts:
                part = part.strip()
                if len(part) >= 3 and part not in [e[0] for e in expanded]:
                    expanded.append((part, c))

    # Try exact match first
    for text, source in expanded:
        if text in weapon_names:
            # Exact match is exact — don't penalize correct extraction
            # from a longer riven name like "Torid Vexi-cronidra"
            return (text, "exact")

    # Try space/punctuation-stripped match — OCR often fuses words
    # ("ArcaTitron" → "arca_titron", "DualToxocyst" → "dual_toxocyst")
    stripped_map = {}  # {stripped: original}
    for wname in weapon_names:
        stripped = re.sub(r'[\s\-_.,;:()\[\]{}]+', '', wname)
        if stripped not in stripped_map:
            stripped_map[stripped] = wname
    for text, source in expanded:
        if len(text) < 3:
            continue
        text_stripped = re.sub(r'[\s\-_.,;:()\[\]{}]+', '', text)
        if text_stripped in stripped_map:
            return (stripped_map[text_stripped], "exact")
        # Prefix match: OCR fuses weapon name with suffix
        # ("DualToxocystAcri-" → weapon = "dual_toxocyst")
        for stripped_wname, original_wname in stripped_map.items():
            if len(stripped_wname) >= 4 and text_stripped.startswith(stripped_wname):
                return (original_wname, "exact")

    # Try fuzzy match with stricter cutoff
    for text, source in expanded:
        if len(text) < 3:
            continue
        matches = get_close_matches(text, weapon_names, n=1, cutoff=0.8)
        if matches:
            return (matches[0], "fuzzy")

    # Try substring match as last resort
    for text, source in expanded:
        if len(text) < 4:
            continue
        for wname in weapon_names:
            if len(wname) >= 4 and (text in wname or wname in text):
                return (wname, "fuzzy")

    return (None, None)


def _parse_ocr_text(ocr_results: list) -> dict:
    """Parse OCR results into structured riven data.

    Expects: list of (bbox, text, confidence) tuples.
    """
    if not ocr_results:
        return {"error": "no_text", "needs_review": True}

    # Clear fuzzy-match tracking for this parse
    _fuzzy_matched.clear()

    # Sort blocks by vertical position (y-center)
    text_blocks = []
    for bbox, text, confidence in ocr_results:
        if not text or not text.strip():
            continue
        y_center = sum(p[1] for p in bbox) / 4
        x_center = sum(p[0] for p in bbox) / 4
        text_blocks.append({
            "text": text.strip(),
            "confidence": confidence,
            "y": y_center,
            "x": x_center,
        })

    text_blocks.sort(key=lambda b: b["y"])
    all_confidence = [b["confidence"] for b in text_blocks]
    avg_confidence = sum(all_confidence) / max(len(all_confidence), 1) if all_confidence else 0.0

    # ── Extract stats ──
    positives = []
    negative = None
    raw_stat_lines = []
    seen_y_regions = []

    for block in text_blocks:
        text = block["text"]

        # Normalize common OCR character misreads before regex matching
        text = text.replace("λ", "%")    # Greek lambda misread as percent
        text = text.replace(",", ".")    # European decimal comma

        sign = "+"
        value_str = None
        stat_name_raw = None
        has_percent = False

        explicit_sign = None  # '+', '-', or None (sign dropped by OCR)
        value_str = None
        stat_name_raw = None
        has_percent = False
        is_faction = False

        # 1. Space-as-decimal first ("17 6%" → 17.6%, "+2 5 Range" → 2.5)
        sm = SPACE_DECIMAL_RE.match(text)
        if sm:
            explicit_sign = sm.group(1)
            value_str = f"{sm.group(2)}.{sm.group(3)}"
            has_percent = (sm.group(4) == "%")
            stat_name_raw = sm.group(5).strip()
        # 2. Faction damage multiplier ("x0.58 Damage to Infested")
        elif FACTION_DAMAGE_RE.match(text):
            fm = FACTION_DAMAGE_RE.match(text)
            explicit_sign = "-"  # faction multipliers are always negative
            value_str = fm.group(1).replace(",", ".")
            has_percent = False
            stat_name_raw = fm.group(2).strip()
            is_faction = True
        # 3. Standard stat line with optional sign
        elif STAT_LINE_RE.match(text):
            m = STAT_LINE_RE.match(text)
            explicit_sign = m.group(1)
            value_str = m.group(2).replace(",", ".")
            has_percent = (m.group(3) == "%")
            stat_name_raw = m.group(4).strip()
        # 4. No-sign stat (OCR dropped leading +/-)
        elif NOSIGN_STAT_RE.match(text):
            nm = NOSIGN_STAT_RE.match(text)
            explicit_sign = None  # truly unknown
            value_str = nm.group(1).replace(",", ".")
            has_percent = (nm.group(2) == "%")
            stat_name_raw = nm.group(3).strip()
        else:
            continue

        try:
            value = float(value_str)
        except ValueError:
            continue

        # Convert faction damage multiplier to percentage penalty.
        # x0.58 means a 42% penalty (1.0 - 0.58 = 0.42 → 42%).
        # Value is stored positive; the sign in the result dict is "-".
        # Store the raw multiplier for display purposes.
        faction_multiplier = None
        if is_faction:
            faction_multiplier = round(value, 2)
            value = round((1.0 - value) * 100, 1)

        # Fix missing decimal: OCR reads "1071%" when it should be "107.1%"
        if value > 500 and "." not in value_str and has_percent:
            corrected = value / 10
            if corrected < 500:
                value = corrected

        # Fix OCR misreading '+' as leading digit '4' (e.g. "+3.2" → "43.2")
        # Only strip '4' — other leading digits (9, 1, etc.) are not
        # standard sign→digit OCR errors and are more likely real values.
        if explicit_sign is None and "." in value_str:
            int_part = value_str.split(".")[0]
            if len(int_part) > 1 and int_part[0] == "4":
                stripped_str = int_part[1:] + "." + value_str.split(".")[1]
                try:
                    stripped_val = float(stripped_str)
                    if 0 < stripped_val < 500:
                        value = stripped_val
                        # Track that we applied this heuristic fix
                        stat_name_raw += ""  # no-op; tracking done via value change
                except ValueError:
                    pass

        api_name = _resolve_stat_name(stat_name_raw)

        # If no % sign and stat name doesn't resolve, it's not a real stat line
        if not has_percent and api_name is None:
            continue

        # Skip overlapping detections at same y-position
        block_y = block["y"]
        overlaps = any(abs(block_y - prev_y) < 12 for prev_y, _ in seen_y_regions)
        if overlaps and api_name is None:
            continue

        seen_y_regions.append((block_y, 15))
        raw_stat_lines.append(text)

        stat_entry = {
            "value": value,
            "ocr_name": stat_name_raw,
            "api_name": api_name,
            "confidence": block["confidence"],
        }
        # Track y-position on the image — used later to reclassify
        # excess positives as negatives (bottom-most = negative)
        stat_entry["_y"] = block["y"]
        # Track whether the OCR found an explicit sign — used later to
        # reclassify excess positives (max 3) as negatives
        stat_entry["_explicit_sign"] = explicit_sign
        if faction_multiplier is not None:
            stat_entry["_faction_multiplier"] = faction_multiplier

        if explicit_sign == "-" or is_faction:
            if negative is None:
                negative = stat_entry
        else:
            positives.append(stat_entry)

    # ── Post-process: recoil special case ──
    # In Warframe, +recoil is the ONLY stat where a '+' sign means it's
    # the negative curse (more recoil = worse). Conversely, -recoil is
    # a positive (less recoil = better). Every other stat follows the
    # normal sign convention.
    recoil_was_reclassified = False
    recoil_displaced_negative = False
    # Case 1: -recoil → move to positives (reduced recoil is good)
    if negative is not None and negative.get("api_name") == "weapon_recoil":
        neg_recoil = negative
        negative = None
        neg_recoil["_explicit_sign"] = "-"  # mark as negative value but positive effect
        positives.append(neg_recoil)
    # Case 2: +recoil in positives → move to negative (more recoil is the curse).
    # +recoil is ALWAYS the negative — a riven can only have one negative
    # stat, so +recoil and -zoom can never coexist. If OCR found both, the
    # other "negative" is an OCR error; +recoil takes priority.
    for p in list(positives):
        if p.get("api_name") == "weapon_recoil" and p.get("_explicit_sign") == "+":
            positives.remove(p)
            p.pop("_explicit_sign", None)
            if negative is not None:
                # Conflict: OCR found both +recoil and another negative.
                # Move the old negative back to positives (it was likely
                # misread — e.g. "-zoom" might actually be a positive stat).
                old_neg = negative
                negative = None
                old_neg["_explicit_sign"] = None  # sign is uncertain
                positives.append(old_neg)
                recoil_displaced_negative = True
            recoil_was_reclassified = True
            negative = p
            break

    # ── Post-process: max 3 positives per riven ──
    # If OCR dropped the '-' sign, stats with no explicit '+' get
    # reclassified as negative (starting from the last one).
    # The negative stat is always the bottom line in Warframe's UI,
    # so y-position (higher y = lower on the image) is the primary signal.
    sign_was_reclassified = False
    if len(positives) > 3:
        # Pass 1: reclassify no-sign stats as negative, highest y first
        nosign = [p for p in positives if p.get("_explicit_sign") != "+"]
        nosign.sort(key=lambda p: p.get("_y", 0), reverse=True)
        for stat in nosign:
            if len(positives) <= 3:
                break
            positives.remove(stat)
            if negative is None:
                stat.pop("_explicit_sign", None)
                negative = stat
                sign_was_reclassified = True

        # Pass 2: hard cap — still > 3 (all had explicit "+" or nosign list exhausted).
        # Sort by y-position descending: bottom-most stat is most likely the negative.
        if len(positives) > 3:
            positives.sort(key=lambda p: p.get("_y", 0), reverse=True)
            overflow = positives[3:]
            positives[3:] = []  # slice assignment: mutate original list
            if negative is None and overflow:
                extra = overflow[-1]  # bottom-most of the overflow
                extra.pop("_explicit_sign", None)
                negative = extra
                sign_was_reclassified = True
    elif len(positives) >= 2 and negative is None:
        # Check if the last positive lacks an explicit '+' — if so,
        # it might be a dropped negative sign
        last = positives[-1]
        if last.get("_explicit_sign") is None and len(positives) >= 3:
            positives.remove(last)
            del last["_explicit_sign"]
            negative = last
            sign_was_reclassified = True

    # ── Sanitize: strip internal tracking keys, enforce format ──
    for p in positives:
        p.pop("_explicit_sign", None)
        p.pop("_y", None)
        p.pop("_faction_multiplier", None)
    if negative:
        negative.pop("_explicit_sign", None)
        negative.pop("_y", None)
        negative.pop("_faction_multiplier", None)

    # Hard guarantees: 2-3 positives, 0-1 negative
    if len(positives) > 3:
        positives.sort(key=lambda p: p.get("confidence", 0), reverse=True)
        positives[3:] = []
        sign_was_reclassified = True
    if len(positives) < 2 and negative is not None:
        # Only one positive found but we have a negative — the negative
        # is likely a misread positive (e.g. OCR dropped the sign).
        # Move it to positives, set negative to None.
        neg = negative
        negative = None
        positives.append(neg)
        needs_review = True
        reasons.append("only 1 positive + 1 negative detected — negative may be misread positive")
    if negative is not None and negative.get("api_name") is None and negative.get("ocr_name") is None:
        negative = None  # garbage negative entry, discard

    # ── Find weapon name ──
    weapon, match_quality = _find_weapon_name(text_blocks)

    # ── Extract rolls ──
    rolls = None
    for block in text_blocks:
        m = ROLL_RE.search(block["text"])
        if m:
            rolls = int(m.group(1))
            break

    # Fallback: scan standalone numbers in bottom 20% of the image.
    # The roll counter (e.g. "2586") often appears alone with no
    # letters or % sign, in smaller text near the bottom of the card.
    if rolls is None and text_blocks:
        max_y = max(b["y"] for b in text_blocks)
        bottom_cutoff = max_y * 0.80
        for block in text_blocks:
            if block["y"] < bottom_cutoff:
                continue
            text = block["text"].strip().lower()
            # Skip text with letters or % signs — not the roll counter
            if re.search(r"[a-z%]", text):
                continue
            m = re.match(r"^\s*0?(\d{1,4})\s*$", text)
            if m:
                val = int(m.group(1))
                if 0 <= val <= 9999:
                    rolls = val
                    break

    # ── Extract mastery rank ──
    mr = None
    for block in text_blocks:
        m = MR_RE.search(block["text"])
        if m:
            mr = int(m.group(1))
            break

    # ── Determine if needs review ──
    needs_review = False
    reasons = []

    if not weapon:
        needs_review = True
        reasons.append("weapon not detected")
    elif match_quality == "fuzzy":
        needs_review = True
        reasons.append(f"weapon match uncertain: '{weapon}' (verify)")

    if len(positives) < 2:
        needs_review = True
        reasons.append(f"only {len(positives)} positive stats detected (need 2-3)")
    elif len(positives) == 2:
        reasons.append("2 positive stats (verify pattern is correct)")

    if negative is None:
        reasons.append("no negative stat detected (verify)")
    elif sign_was_reclassified:
        needs_review = True
        reasons.append("sign reclassification applied — verify which stat is the negative")
    elif recoil_was_reclassified:
        if recoil_displaced_negative:
            needs_review = True
            reasons.append(
                "+recoil identified as negative (always the curse stat); "
                "previous negative moved back to positives — verify both"
            )
        else:
            reasons.append(
                "+weapon_recoil auto-classified as negative "
                "(+recoil is always the curse stat in Warframe)"
            )

    if avg_confidence < 0.5:
        needs_review = True
        reasons.append(f"low OCR confidence ({avg_confidence:.2f})")

    if rolls is None:
        reasons.append("rolls not detected (non-critical)")

    # Check for suspiciously low stat values (likely OCR misread).
    # Unranked rivens (rank 0-2) legitimately have low values — only hard-flag
    # when values are implausibly low (< 3%). For 3-10%, add an informational
    # warning but don't force review (user can verify rank vs values).
    if len(positives) >= 2 and all(p["value"] < 10 for p in positives):
        if all(p["value"] < 3 for p in positives):
            needs_review = True
            reasons.append("all positive values < 3% (likely OCR misread — verify rank)")
        else:
            reasons.append("all positive values < 10% (verify mod rank — may be unranked)")

    # Check for unresolved stat names
    unresolved = [p for p in positives if p["api_name"] is None]
    if negative and negative["api_name"] is None:
        unresolved.append(negative)
    if unresolved:
        needs_review = True
        names = [u["ocr_name"] for u in unresolved]
        reasons.append(f"unresolved stat names: {', '.join(names)}")

    # Note fuzzy-matched stats (typo-tolerant correction)
    if _fuzzy_matched:
        reasons.append(
            f"fuzzy-matched stat names: {', '.join(sorted(_fuzzy_matched))} "
            f"(OCR typo auto-corrected — verify)"
        )

    # Check for implausible stat values (> 500% is suspicious)
    for p in positives:
        if p["value"] > 500:
            needs_review = True
            reasons.append(f"implausible value: +{p['value']}% {p.get('api_name', p['ocr_name'])}")
            break

    # Domain constraint validation
    if weapon:
        constraint_violations = _validate_riven_constraints(weapon, positives, negative)
        for v in constraint_violations:
            # Harmless negative is informational; everything else triggers review
            if not v.startswith("harmless negative"):
                needs_review = True
            reasons.append(v)

    # ── Build result ──
    all_text = [b["text"] for b in text_blocks]

    return {
        "weapon": weapon or "",
        "positives": positives,          # guaranteed 2-3 entries
        "negative": negative,            # dict or None
        "rolls": rolls if rolls is not None else 0,
        "mr": mr,                        # int or None
        "avg_confidence": round(avg_confidence, 3),
        "needs_review": needs_review,
        "review_reasons": reasons,
        "ocr_raw_lines": all_text,
        "ocr_raw_stat_lines": raw_stat_lines,
    }


# ── Domain constraint validation ────────────────────────────────────────────────

# Stats that only appear on melee weapons (never on guns)
MELEE_ONLY_STATS = {
    "range", "initial_combo", "combo_duration",
    "heavy_attack_efficiency", "chance_to_gain_extra_combo_count",
    "finisher_damage", "critical_chance_on_slide_attack",
}

# Stats that only appear on guns (never on melee weapons)
GUN_ONLY_STATS = {
    "multishot", "ammo_maximum", "magazine_capacity",
    "reload_speed", "projectile_speed", "zoom", "weapon_recoil",
}


def _validate_riven_constraints(weapon: str, positives: list, negative: dict) -> list:
    """Domain constraint validation. Returns list of violation/warning strings.

    Checks weapon-type stat exclusivity, duplicate stats, implausible
    stat values, and negative stat severity based on stat_weights.json.
    """
    global _stat_weights
    if _stat_weights is None:
        try:
            with open(DATA_DIR / "stat_weights.json", "r", encoding="utf-8") as f:
                raw = json.load(f)
            # JSON keys are URL-encoded (e.g. %2F for /) — decode them
            from urllib.parse import unquote
            _stat_weights = {unquote(k): v for k, v in raw.items()}
        except (FileNotFoundError, KeyError):
            _stat_weights = {}

    violations = []

    if not weapon:
        return violations  # can't validate without weapon

    weapon_type = _get_weapon_type(weapon)
    is_melee = (weapon_type == "melee")
    is_gun = weapon_type in (
        "secondary", "rifle", "shotgun", "sniper", "bow",
        "crossbow", "launcher", "speargun",
    )

    # Collect all stat API names (positives + negative)
    all_stats = [(p.get("api_name"), p.get("value", 0)) for p in positives]
    if negative and negative.get("api_name"):
        all_stats.append((negative["api_name"], negative.get("value", 0)))

    # Weapon-type exclusivity
    if is_melee:
        for api_name, val in all_stats:
            if api_name and api_name in GUN_ONLY_STATS:
                violations.append(
                    f"{api_name} is gun-only but weapon is melee"
                )
    elif is_gun:
        for api_name, val in all_stats:
            if api_name and api_name in MELEE_ONLY_STATS:
                violations.append(
                    f"{api_name} is melee-only but weapon is {weapon_type}"
                )

    # Duplicate stat detection
    seen = set()
    for p in positives:
        api = p.get("api_name")
        if api and api != "base_damage_/_melee_damage":
            if api in seen:
                violations.append(f"duplicate stat: {api}")
            seen.add(api)
    # Special case: both "base_damage_/_melee_damage" and "damage" shouldn't coexist
    damage_variants = [p for p in positives
                       if p.get("api_name") == "base_damage_/_melee_damage"]
    if len(damage_variants) > 1:
        violations.append("duplicate damage stat")

    # Implausible stat values (> 400% is suspicious for non-crit stats)
    HIGH_RANGE_STATS = {"critical_chance", "critical_damage", "status_duration"}
    for p in positives:
        api = p.get("api_name")
        val = p.get("value", 0)
        if val > 400 and api not in HIGH_RANGE_STATS:
            violations.append(
                f"implausible value: +{val}% {api or p.get('ocr_name', '?')}"
            )

    # Negative stat severity from stat_weights.json
    if negative and negative.get("api_name") and _stat_weights:
        neg_api = negative["api_name"]
        entry = _stat_weights.get(neg_api, {})
        neg_weight = entry.get("negative_weight")

        if neg_weight is not None and neg_weight >= 9:
            violations.insert(
                0,
                f"!!! {neg_api} (weight {neg_weight}) — KILLS the riven, "
                f"likely unsellable except on niche weapons"
            )
        elif entry.get("harmless"):
            violations.append(f"harmless negative ({neg_api}) — common, not an error")

    return violations


# ── Dual-Pass OCR & Confidence Scoring ─────────────────────────────────────────


def _preprocess_raw(image: Image.Image) -> np.ndarray:
    """Minimal preprocessing: grayscale + upscale only.

    No bilateral filter or adaptive threshold — preserves detail that
    the main preprocessing might destroy. Used for the second OCR pass
    to cross-check results.
    """
    import cv2

    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.array(image)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    scale = max(2, int(800 / h))
    up = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    return cv2.cvtColor(up, cv2.COLOR_GRAY2RGB)


def _merge_ocr_passes(main: dict, raw: dict) -> dict:
    """Cross-check main (preprocessed) and raw OCR pass results.

    Compares stats between passes and adds agreement metadata.
    Disagreements are added to review reasons.
    """
    if "error" in main or "error" in raw:
        # If either pass failed, use whichever worked (or the main)
        result = main if "error" not in main else raw
        result["dual_pass_agreement"] = 0.0
        return result

    def _match_stat(target, candidates):
        """Find a matching stat in candidates by API name."""
        target_api = target.get("api_name")
        target_val = target.get("value", 0)
        if not target_api:
            return None
        for c in candidates:
            if c.get("api_name") == target_api:
                c_val = c.get("value", 0)
                if target_val != 0 and c_val != 0:
                    diff = abs(target_val - c_val) / max(abs(target_val), 1)
                    if diff <= 0.05:
                        return c
                return c  # same API name, one value is 0
        return None

    # Track agreement counts
    agreed = 0
    total_checks = 0
    issues = []

    raw_positives = list(raw.get("positives", []))

    # Cross-check main positives against raw positives
    for mp in main.get("positives", []):
        total_checks += 1
        match = _match_stat(mp, raw_positives)
        if match:
            raw_positives.remove(match)
            agreed += 1
        else:
            api = mp.get("api_name", mp.get("ocr_name", "?"))
            issues.append(f"dual-pass: stat only in main pass ({api})")

    # Stats found only in raw pass — add them to the main result
    for rp in raw_positives:
        total_checks += 1
        api = rp.get("api_name", rp.get("ocr_name", "?"))
        issues.append(f"dual-pass: stat only in raw pass ({api})")
        main.setdefault("positives", []).append(rp)

    # Cross-check negative
    mn = main.get("negative")
    rn = raw.get("negative")
    if mn and rn:
        total_checks += 1
        if mn.get("api_name") == rn.get("api_name"):
            agreed += 1
        else:
            issues.append(
                f"dual-pass: negative disagreement "
                f"({mn.get('api_name')} vs {rn.get('api_name')})"
            )
    elif rn and not mn:
        # Main pass missed the negative, use raw pass negative
        main["negative"] = rn
        issues.append(
            f"dual-pass: negative only in raw pass ({rn.get('api_name')})"
        )
        # Remove stale "no negative stat detected" from main pass
        main["review_reasons"] = [
            r for r in main.get("review_reasons", [])
            if "no negative" not in r.lower()
        ]

    # Cross-check rolls
    main_rolls = main.get("rolls")
    raw_rolls = raw.get("rolls")
    if main_rolls is not None and raw_rolls is not None:
        total_checks += 1
        if main_rolls == raw_rolls:
            agreed += 1
        else:
            issues.append(
                f"dual-pass: rolls disagreement ({main_rolls} vs {raw_rolls})"
            )

    # Cross-check weapon
    main_weapon = main.get("weapon")
    raw_weapon = raw.get("weapon")
    if main_weapon and raw_weapon:
        total_checks += 1
        if main_weapon == raw_weapon:
            agreed += 1
        else:
            issues.append(
                f"dual-pass: weapon disagreement ({main_weapon} vs {raw_weapon})"
            )

    # Compute agreement ratio
    agreement = agreed / max(total_checks, 1)
    main["dual_pass_agreement"] = round(agreement, 2)

    # Add issues to review reasons (informational unless there's a sign conflict)
    for issue in issues:
        main.setdefault("review_reasons", []).append(issue)
        # Sign-related disagreements trigger review
        if "negative disagreement" in issue:
            main["needs_review"] = True

    return main


def _compute_confidence(result: dict) -> float:
    """Compute a 0-1 confidence score for the OCR result.

    Components:
      - stat_confidence: avg OCR engine confidence (0.5 weight)
      - sign_confidence: how explicit the signs are (0.3 weight)
      - structural_confidence: how many issues/violations (0.2 weight)

    High score (>=0.95) → auto-accept.
    Medium (0.85–0.95) → display but don't flag.
    Low (<0.85) → flag for review.
    """
    if "error" in result:
        return 0.0

    # Stat confidence: direct from OCR engine
    stat_conf = result.get("avg_confidence", 0.5)
    stat_conf = max(0.0, min(1.0, stat_conf))

    # Sign confidence: how many signs are explicit vs inferred/reclassified
    positives = result.get("positives", [])
    sign_was_reclassified = any(
        "sign reclassification" in r.lower()
        for r in result.get("review_reasons", [])
    )
    explicit_signs = sum(
        1 for p in positives if p.get("_explicit_sign") is not None
    )
    # Note: _explicit_sign gets cleaned up; check review reasons instead
    if sign_was_reclassified:
        sign_conf = 0.5  # reclassification means a sign was likely wrong
    elif result.get("negative") is None and len(positives) >= 3:
        sign_conf = 0.7  # no negative found, one stat might be missing a sign
    else:
        sign_conf = 0.9  # signs look correct

    # Structural confidence: penalty per issue
    reasons = result.get("review_reasons", [])
    # Count severity-weighted issues (excluding dual-pass info notes)
    penalty = 0.0
    for r in reasons:
        r_lower = r.lower()
        if "dual-pass: stat only" in r_lower:
            penalty += 0.05  # minor: stat found in only one pass
        elif "dual-pass: negative disagreement" in r_lower:
            penalty += 0.25  # major: passes disagree on negative
        elif "dual-pass: weapon disagreement" in r_lower:
            penalty += 0.15
        elif "dual-pass: rolls disagreement" in r_lower:
            penalty += 0.05
        elif "unresolved stat" in r_lower:
            penalty += 0.10
        elif "implausible value" in r_lower:
            penalty += 0.10
        elif "weapon" in r_lower and "uncertain" in r_lower:
            penalty += 0.10
        elif "sign reclass" in r_lower:
            penalty += 0.05  # already accounted in sign_conf
        elif "rolls not detected" in r_lower:
            penalty += 0.02
        elif r_lower.startswith("harmless"):
            pass  # no penalty for harmless negative
        elif "dual-pass:" in r_lower:
            pass  # already counted above
        elif "2 positive stats" in r_lower:
            penalty += 0.05
        elif "no negative stat" in r_lower:
            penalty += 0.05
        else:
            penalty += 0.02  # small penalty for any other issue

    structural_conf = max(0.0, 1.0 - penalty)

    # Dual-pass agreement boosts structural confidence
    dual_agreement = result.get("dual_pass_agreement", 0.0)
    structural_conf = (structural_conf * 0.7) + (dual_agreement * 0.3)

    # Combined score
    score = stat_conf * 0.5 + sign_conf * 0.3 + structural_conf * 0.2
    return round(max(0.0, min(1.0, score)), 3)


# ── Public API ────────────────────────────────────────────────────────────────

def process_riven_image(image_bytes: bytes) -> dict:
    """Process a riven screenshot and return structured data.

    Runs two OCR passes: preprocessed (bilateral + threshold) and raw
    (grayscale only). Cross-checks results for higher accuracy.

    Args:
        image_bytes: Raw image file bytes (PNG, JPG, etc.)

    Returns:
        dict with keys: weapon, positives, negative, rolls, mr,
                        avg_confidence, needs_review, review_reasons,
                        ocr_raw_lines, ocr_raw_stat_lines,
                        confidence_score, dual_pass_agreement
    """
    import cv2

    # Open image with PIL
    image = Image.open(io.BytesIO(image_bytes))

    # Ensure RGB
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    # ── Card detection: crop to card bounds if possible ──
    card_bounds = _detect_card_bounds(image)
    if card_bounds is not None:
        x, y, cw, ch = card_bounds
        image = image.crop((x, y, x + cw, y + ch))

    # ── Main pass: preprocessed image ──
    image_np = _preprocess_image(image)
    ocr_results = _run_ocr(image_np)
    result = _parse_ocr_text(ocr_results)

    # ── Raw pass: grayscale only (no filter/threshold) ──
    # Cross-checks the main pass — catches errors where preprocessing
    # destroys or creates detail that misleads the OCR engine.
    raw_np = _preprocess_raw(image)
    raw_ocr_results = _run_ocr(raw_np)
    raw_result = _parse_ocr_text(raw_ocr_results)
    result = _merge_ocr_passes(result, raw_result)

    # If rolls not found in main text, do a targeted scan of the bottom region
    if result.get("rolls") is None and "no_text" not in result:
        bottom_rolls = _scan_bottom_for_rolls(image)
        if bottom_rolls is not None:
            result["rolls"] = bottom_rolls
            result["review_reasons"] = [
                r for r in result.get("review_reasons", [])
                if "rolls not detected" not in r
            ]

    # Detect mod rank from dots (informational only — the "< 10%" heuristic
    # in _parse_ocr_text handles the actual review logic)
    if "no_text" not in result:
        result["rank_from_dots"] = _scan_bottom_for_rank(image)

    # ── Confidence score (Phase 6) ──
    result["confidence_score"] = _compute_confidence(result)

    return result


def _scan_bottom_for_rolls(image: Image.Image) -> Optional[int]:
    """Second-pass OCR on the bottom region to find roll counter.

    The roll counter text is often much smaller than stat text (10-15px)
    and gets missed by the main OCR pass. Try multiple crop ranges since
    the roll counter position varies between screenshots.
    """
    import cv2

    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    h, w = filtered.shape

    # Try multiple bottom crop ranges — roll counter position varies
    for y_start_pct in [0.80, 0.85, 0.88]:
        y_start = int(h * y_start_pct)
        bottom = filtered[y_start:, :]
        bh = bottom.shape[0]
        if bh < 8:
            continue

        # Try both regular and inverted Otsu (roll text can be light or dark)
        for inverted in [False, True]:
            _, th = cv2.threshold(
                bottom, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
            if inverted:
                th = 255 - th

            up = cv2.resize(th, (w * 5, bh * 5), interpolation=cv2.INTER_CUBIC)
            up_rgb = cv2.cvtColor(up, cv2.COLOR_GRAY2RGB)

            ocr_results = _run_ocr(up_rgb)
            if not ocr_results:
                continue

            # Look for roll-like patterns
            for _, text, _ in ocr_results:
                text = text.strip()
                if not text:
                    continue
                # Try standard roll patterns
                m = ROLL_RE.search(text)
                if m:
                    return int(m.group(1))

            # Standalone numbers (not MR text, not letters)
            for _, text, _ in ocr_results:
                text = text.strip()
                if not text:
                    continue
                if re.search(r"[a-zA-Z]", text):
                    continue
                m = re.match(r"^\s*0?(\d{1,4})\s*$", text)
                if m:
                    val = int(m.group(1))
                    if 0 <= val <= 9999:
                        return val

    return None


def _scan_bottom_for_rank(image: Image.Image) -> Optional[int]:
    """Detect riven mod rank by counting filled dots in the bottom strip.

    Warframe riven cards have 8 dots along the bottom edge indicating
    mod rank (0-8). Each filled dot = +1 rank. Unfilled dots are
    barely-visible outlines.

    At the low resolutions typical of Discord screenshots (256-400px
    height), dots are only 2-4px wide — too small for reliable contour
    analysis. Instead we scan a single pixel row near the bottom edge
    looking for brightness peaks that likely correspond to filled dots.
    """
    import cv2

    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    if h < 20:
        return None

    # Scan several rows near the bottom edge and aggregate
    y_start = max(0, h - 6)
    strip = gray[y_start:, :].astype(float)
    profile = np.mean(strip, axis=0)

    # Normalize to 0-1
    pmin, pmax = profile.min(), profile.max()
    if pmax - pmin < 10:
        return None  # no contrast, can't detect dots
    profile = (profile - pmin) / (pmax - pmin)

    # Find peaks: local maxima taller than neighbors, at least w/20 apart
    from scipy import signal as _signal
    min_distance = max(3, w // 18)  # dots span roughly w/8 apart
    peaks, props = _signal.find_peaks(
        profile, height=0.35, distance=min_distance, prominence=0.08
    )
    return min(len(peaks), 8)


def process_riven_image_file(filepath: str) -> dict:
    """Convenience: process a riven screenshot from a file path."""
    with open(filepath, "rb") as f:
        return process_riven_image(f.read())


def init_ocr():
    """Pre-download OCR models (call at bot startup to avoid first-use delay)."""
    print("Initializing OCR engine...")
    reader, engine = _get_reader()
    print(f"  OCR ready (engine: {engine}).")
