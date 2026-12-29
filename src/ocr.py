"""
OCR module for reading Warframe riven mod screenshots.

Uses RapidOCR (ONNX-based, fast) as primary engine with EasyOCR (PyTorch) as fallback.
Extracts: weapon name, stat lines, roll count, mastery rank.
Returns structured data or flags for manual review.
"""

import json
import logging
import math
import re
import io
import unicodedata
from difflib import get_close_matches, SequenceMatcher
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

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
    """Lazy-init OCR engine. Uses ocr_engine module (PaddleOCR → RapidOCR → EasyOCR)."""
    global _engine, _reader
    if _reader is not None:
        return _reader, _engine

    from ocr_engine import build_reader
    import logging as _logging
    import os as _os
    import sys as _sys

    # Suppress engine init noise
    with open(_os.devnull, "w", encoding="utf-8") as _devnull:
        _old = _sys.stdout
        _sys.stdout = _devnull
        try:
            _reader = build_reader()
        finally:
            _sys.stdout = _old

    # Determine which engine we got
    cls_name = type(_reader).__name__
    if "Rapid" in cls_name:
        _engine = "rapidocr"
    elif "Paddle" in cls_name:
        _engine = "paddleocr"
    else:
        _engine = "easyocr"
    return _reader, _engine


def _run_ocr(image_np: np.ndarray) -> list:
    """Run OCR on a preprocessed image. Returns list of (bbox, text, confidence) tuples."""
    import tempfile
    import cv2

    reader, engine = _get_reader()

    # If the reader accepts image paths, write to temp file
    if hasattr(reader, "readtext"):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            cv2.imwrite(str(tmp_path), cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
        try:
            return reader.readtext(str(tmp_path))
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # Fallback: try calling reader directly with numpy array (EasyOCR path)
    if engine == "easyocr":
        return _reader.readtext(image_np)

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

# OCR confusable normalization: digits that look like letters between letters
def _normalize_ocr_confusables(text: str) -> str:
    """Replace digits 0/5/8 with o/s/b when surrounded by letters."""
    normalized = (text or "").lower()
    substitutions = {"0": "o", "5": "s", "8": "b"}
    for source, target in substitutions.items():
        normalized = re.sub(
            rf"(?<=[a-z]){re.escape(source)}+(?=[a-z])",
            lambda match: target * len(match.group(0)),
            normalized,
        )
    return normalized


def normalize_stat_text(text: str) -> str:
    """Normalize dashes, parentheses, and decimal commas in OCR text."""
    # Strip diacritics: OCR sometimes reads "Électricity"
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )
    normalized = (
        text.replace("~", "-")
        .replace("–", "-")
        .replace("−", "-")
        .replace("（", "(")
        .replace("）", ")")
    )
    normalized = re.sub(r"(?<=\d),(?=\d)", ".", normalized)
    normalized = re.sub(r"(?<=\d)\s+(?=[\d.,])", "", normalized)
    normalized = re.sub(r"(?<=[\d.,])\s+(?=\d)", "", normalized)
    # OCR confuses 0 with O: "O.63" → "0.63", "o.5" → "0.5"
    normalized = re.sub(r"\b[Oo](?=\.\d)", "0", normalized)
    # Also fix missing x-prefix: "0.63" at start of line → "x0.63"
    normalized = re.sub(r"^(\d+\.?\d*)\s+(Damage\s+(to|vs))", r"x\1 \2", normalized, flags=re.IGNORECASE)
    return normalized.strip()


def _starts_with_stat_value(text: str) -> bool:
    """Check if text starts with a stat value token (sign, number, x-prefix).

    Also catches OCR O/0 confusion: "O.63" starts with letter-O but is
    actually the number 0.63 (or faction multiplier x0.63 with x dropped).
    """
    return bool(re.match(
        r"^\s*[+-]?\s*(?:x\s*)?[Oo\d]",
        text or "", flags=re.IGNORECASE,
    )) and not bool(re.match(r"^\s*[Oo][A-Za-z]{2,}", text or ""))


# Regex for a stat value token: optional sign + optional x-prefix + number + optional unit
STAT_VALUE_TOKEN_RE = re.compile(
    r"(?P<sign>[+-])?\s*(?P<prefix>x)?\s*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>%|m|s|x)?",
    re.IGNORECASE,
)

# Regex for a stat line: optional sign + optional x-prefix + number + optional unit + name
STAT_LINE_RE = re.compile(
    r"(?P<sign>[+-])?\s*(?P<prefix>x)?\s*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>%|m|s|x)?\s*(?P<name>.*)",
    re.IGNORECASE,
)


def prefer_last_leading_stat_value(text: str) -> str:
    """When OCR concatenates multiple stat values, keep only the last leading one."""
    stripped = (text or "").strip()
    if not stripped:
        return stripped

    matches = []
    position = 0
    while position < len(stripped):
        match = STAT_VALUE_TOKEN_RE.match(stripped, position)
        if not match:
            break
        token = stripped[position : match.end()]
        if not re.search(r"\d", token):
            break
        matches.append(match)
        position = match.end()
        while position < len(stripped) and stripped[position].isspace():
            position += 1
        next_char = stripped[position : position + 1]
        if next_char and next_char not in "+-xX0123456789":
            break

    if len(matches) < 2:
        return stripped

    last = matches[-1]
    prefix = (last.group("prefix") or "").strip()
    unit = (last.group("unit") or "").strip()
    previous_was_multiplier = any(
        (match.group("prefix") or "").lower() == "x"
        or (match.group("unit") or "").lower() == "x"
        for match in matches[:-1]
    )
    if not prefix and not unit and previous_was_multiplier:
        start_text = stripped[last.start() : last.end()]
        return f"x{start_text}{stripped[position:]}".strip()
    if not prefix and unit.lower() == "x":
        start_text = stripped[last.start() : last.end()]
        start_text = f"x{start_text[:-1]}"
        return f"{start_text}{stripped[position:]}".strip()
    return f"{stripped[last.start():last.end()]}{stripped[position:]}".strip()


# A locked stat's padlock icon OCRs as a short leading glyph in front of
# the sign: "0+140.5% Heavy Attack". The glyph varies by engine ("0", "8",
# "@", ...), so match any leading fragment up to 3 chars before a signed
# value. Left in place it hides the sign and the line no longer reads as
# a stat line, so a wrapped name below it ("Wind Up Speed") never merges.
LOCK_ICON_PREFIX_RE = re.compile(r"^.{0,3}?(?=[+-]\s*\d)")


def merge_wrapped_stat_lines(texts: list) -> tuple:
    """Merge OCR text lines where a stat name was split across multiple boxes.

    Returns (merged_lines, locked_flags): a non-empty padlock prefix before
    the sign marks the stat as locked in-game.
    """
    merged = []
    locked_flags = []
    i = 0
    while i < len(texts):
        line = normalize_stat_text(texts[i])
        if not line:
            i += 1
            continue
        lock_match = LOCK_ICON_PREFIX_RE.match(line)
        locked = bool(lock_match and lock_match.end() > 0)
        line = LOCK_ICON_PREFIX_RE.sub("", line)

        stat_match = STAT_LINE_RE.match(line)
        is_stat_line = bool(
            stat_match
            and (
                stat_match.group("sign")
                or stat_match.group("prefix")
                or stat_match.group("unit")
            )
        )
        stat_name = (stat_match.group("name") or "") if stat_match else ""

        # Value/name split with the name box ABOVE the value box: the
        # engine can split one stat into two boxes whose y-centers swap
        # ("Slash" sorts above "-64.1%"). A nameless value line adopts a
        # name-only fragment directly above it -> "-64.1% Slash".
        if is_stat_line and not re.search(r"[A-Za-z]", stat_name) and merged:
            prev = merged[-1]
            if (
                not re.search(r"[0-9+\-]", prev)
                and len(re.sub(r"[^A-Za-z]", "", prev)) >= 2
                and _resolve_stat_name(prev) is not None
            ):
                merged[-1] = f"{line} {prev}"
                locked_flags[-1] = locked_flags[-1] or locked
                i += 1
                continue

        if is_stat_line:
            j = i + 1
            merged_count = 0
            # A name can be split into several boxes ("Ammo" + "Efficiency"
            # below the value line); take up to three continuation fragments
            # so multi-word names aren't cut to their first word.
            while j < len(texts) and merged_count < 3:
                next_line = normalize_stat_text(texts[j])
                if not next_line:
                    j += 1
                    continue
                if MR_RE.search(next_line) or "REMAINING" in next_line.upper():
                    break
                if _starts_with_stat_value(LOCK_ICON_PREFIX_RE.sub("", next_line)):
                    break
                # Only merge if the continuation line looks like a real
                # stat-name fragment: ≥ 2 alphabetical characters.
                # Single chars ("F", "@") and digits-only are OCR noise.
                if len(re.sub(r"[^A-Za-z]", "", next_line)) < 2:
                    break
                # If the fragment is actually the name of a nameless
                # value line directly below, it belongs to that line —
                # the adoption logic above will attach it there.
                if j + 1 < len(texts):
                    following_match = STAT_LINE_RE.match(
                        LOCK_ICON_PREFIX_RE.sub(
                            "", normalize_stat_text(texts[j + 1])
                        )
                    )
                    if (
                        following_match
                        and (
                            following_match.group("sign")
                            or following_match.group("prefix")
                            or following_match.group("unit")
                        )
                        and not re.search(
                            r"[A-Za-z]", following_match.group("name") or ""
                        )
                    ):
                        # Unless the fragment completes a known multi-word
                        # name ("Ammo" + "Efficiency"): long stat names can
                        # split into several boxes too, and the leftover
                        # fragment would otherwise be adopted by the next
                        # stat's value line.
                        current_match = STAT_LINE_RE.match(line)
                        current_name = (current_match.group("name") or "").strip()
                        if not current_name or not _is_known_stat_name(
                            f"{current_name} {next_line}"
                        ):
                            break
                line = f"{line} {next_line}"
                merged_count += 1
                j += 1
            merged.append(line)
            locked_flags.append(locked)
            i = j
            continue

        merged.append(line)
        locked_flags.append(locked)
        i += 1

    return merged, locked_flags


MR_LINE_RE = re.compile(r"\bMR\s*\d+", re.IGNORECASE)
RANK_POLARITY_LINE_RE = re.compile(r"^\s*\d{1,2}\s*[A-Za-z]\s*$")

# ── Stat extraction (from run_ocr.py) ────────────────────────────────────────────

@dataclass
class RawStatLine:
    value: float
    unit: str
    raw_name: str
    raw_text: str
    negative_slot: bool | None = None
    locked: bool = False

INVERTED_SIGN_STATS = {"Recoil"}

VARIANT_PREFIXES = {
    "kuva", "tenet", "coda", "prisma", "dex",
    "telos", "vaykor", "sancti", "synoid", "rakta",
    "secura", "mara", "mk1", "mk-1",
}

VARIANT_SUFFIXES = {"prime", "vandal", "wraith", "prisma", "dex"}


def extract_raw_stats(texts):
    """Extract RawStatLine entries from merged OCR text lines (run_ocr.py logic)."""
    raw_stats = []
    stat_line_indices = []
    for idx, text in enumerate(texts):
        if MR_LINE_RE.search(text) or "REMAINING" in text.upper():
            continue
        if RANK_POLARITY_LINE_RE.fullmatch(text.strip()):
            continue
        if not re.search(r"\d", text):
            continue
        parsed_text = prefer_last_leading_stat_value(normalize_stat_text(text))
        match = STAT_LINE_RE.match(parsed_text)
        if not match:
            continue

        name = re.sub(r"^[^A-Za-z]+", "", match.group("name") or "").strip()
        name = re.sub(r"\s+", " ", name)
        if not re.search(r"[A-Za-z]", name):
            continue

        sign = -1 if match.group("sign") == "-" else 1
        value = float(match.group("number"))
        unit = match.group("unit") or ""
        prefix_x = match.group("prefix")
        has_prefix_x = prefix_x is not None and prefix_x.lower() == "x"

        if unit.lower() == "x" or has_prefix_x:
            value = round((value - 1.0) * 100, 1)
            unit = "%"
            sign = 1

        value *= sign
        raw_stats.append(RawStatLine(value=value, unit=unit, raw_name=name, raw_text=parsed_text))
        stat_line_indices.append(idx)
    return raw_stats, stat_line_indices


def generate_sign_scenarios(raw_stats):
    """Enumerate all sign interpretations for ambiguous stat sets (run_ocr.py logic)."""
    def is_likely_inverted(stat):
        raw_name_lower = stat.raw_name.lower()
        for inverted_name in INVERTED_SIGN_STATS:
            if inverted_name.lower() in raw_name_lower or raw_name_lower in inverted_name.lower():
                return True
        return False

    def clone_with_value(stat, value, negative_slot=None):
        return RawStatLine(
            value=value, unit=stat.unit, raw_name=stat.raw_name,
            raw_text=stat.raw_text,
            negative_slot=negative_slot if negative_slot is not None else stat.negative_slot,
            locked=stat.locked,
        )

    def preferred_value(stat, negative=False):
        if is_likely_inverted(stat):
            return stat.value
        return -abs(stat.value) if negative else abs(stat.value)

    def has_explicit_negative(stat):
        return stat.value < 0 and not is_likely_inverted(stat)

    stats = list(raw_stats)
    n = len(stats)
    scenarios = []

    if n >= 4:
        scenario = []
        for idx, stat in enumerate(stats):
            if idx == n - 1:
                scenario.append(clone_with_value(stat, preferred_value(stat, negative=True), negative_slot=True))
            else:
                scenario.append(clone_with_value(stat, preferred_value(stat), negative_slot=False))
        scenarios.append(scenario)
        return scenarios

    if n == 3:
        if any(has_explicit_negative(stat) for stat in stats):
            scenarios.append([clone_with_value(stat, stat.value, negative_slot=stat.value < 0) for stat in stats])
            return scenarios
        scenarios.append([clone_with_value(stat, preferred_value(stat), negative_slot=False) for stat in stats])
        scenario = []
        for idx, stat in enumerate(stats):
            if idx == n - 1:
                scenario.append(clone_with_value(stat, preferred_value(stat, negative=True), negative_slot=True))
            else:
                scenario.append(clone_with_value(stat, preferred_value(stat), negative_slot=False))
        scenarios.append(scenario)
        return scenarios

    scenarios.append([clone_with_value(stat, preferred_value(stat), negative_slot=False) for stat in stats])
    return scenarios


def detect_mod_rank(texts, weapon_name, default_rank=8):
    """Detect mod rank from digits 10-18 near weapon name line (run_ocr.py logic)."""
    def extract_mod_rank(text):
        for digits in re.findall(r"\d+", text):
            if len(digits) <= 2:
                value = int(digits)
                if 10 <= value <= 18:
                    return value - 10
                continue
            for start in range(len(digits) - 2, -1, -1):
                value = int(digits[start:start + 2])
                if 10 <= value <= 18:
                    return value - 10
        return None

    weapon_norm = _normalize_ocr_confusables(weapon_name)
    weapon_norm = re.sub(r"[^a-z0-9]+", "", weapon_norm)
    best_index = None
    best_score = 0.0

    for idx, text in enumerate(texts):
        stripped = text.strip()
        if not stripped:
            continue
        if MR_LINE_RE.search(stripped):
            continue
        text_norm = _normalize_ocr_confusables(stripped)
        text_norm = re.sub(r"[^a-z0-9]+", "", text_norm)
        score_full = SequenceMatcher(None, weapon_norm, text_norm).ratio()
        leading_token = re.split(r"[^A-Za-z0-9]+", stripped)[0]
        token_norm = _normalize_ocr_confusables(leading_token)
        token_norm = re.sub(r"[^a-z0-9]+", "", token_norm)
        score_token = SequenceMatcher(None, weapon_norm, token_norm).ratio() if leading_token else 0.0
        score = max(score_full, score_token)
        if score > best_score:
            best_score = score
            best_index = idx

    if best_index is None or best_score < 0.4:
        return default_rank

    same_line_rank = extract_mod_rank(texts[best_index])
    if same_line_rank is not None:
        return same_line_rank

    for prev_idx in range(best_index - 1, -1, -1):
        candidate = texts[prev_idx].strip()
        if not candidate:
            continue
        if MR_LINE_RE.search(candidate):
            break
        rank = extract_mod_rank(candidate)
        if rank is not None:
            return rank
        break

    return default_rank


def get_weapon_line_above_stats(texts, stat_line_indices):
    """Find the weapon name line(s) immediately above the stat lines."""
    if not stat_line_indices:
        return None
    first_stat_idx = min(stat_line_indices)
    weapon_lines = []
    for idx in range(first_stat_idx - 1, -1, -1):
        if len(weapon_lines) >= 2:
            break
        line = texts[idx].strip()
        if not line:
            continue
        if MR_LINE_RE.search(line):
            continue
        if re.match(r"^[+-]?\d", line):
            continue
        weapon_lines.append(line)
    if not weapon_lines:
        return None
    return " ".join(reversed(weapon_lines))


# ── Enhanced weapon detection (from run_ocr.py) ──────────────────────────────────

def _find_token_subsequence(haystack, needle):
    if not needle or len(needle) > len(haystack):
        return None
    limit = len(haystack) - len(needle) + 1
    for idx in range(limit):
        if list(haystack[idx:idx + len(needle)]) == list(needle):
            return idx
    return None


def tokenize_words(text):
    text_norm = _normalize_ocr_confusables(text)
    return [token for token in re.findall(r"[A-Za-z0-9]+", text_norm) if token]


def _normalize_for_match(text):
    return re.sub(r"[^a-z0-9]+", "", _normalize_ocr_confusables(text))


def find_variants(base_weapon, dispositions, required_token=None):
    """Expand a base weapon name into all known variants (Kuva, Tenet, Prime, etc.)."""
    def variant_base_candidates(weapon_name):
        candidates = [weapon_name]
        lower_name = weapon_name.lower()
        for suffix in VARIANT_SUFFIXES:
            suffix_token = f" {suffix}"
            if lower_name.endswith(suffix_token):
                candidates.append(weapon_name[:-len(suffix_token)])
        for prefix in VARIANT_PREFIXES:
            prefix_token = f"{prefix} "
            alt_prefix = f"{prefix}-"
            if lower_name.startswith(prefix_token):
                candidates.append(weapon_name[len(prefix_token):])
            elif lower_name.startswith(alt_prefix):
                candidates.append(weapon_name[len(alt_prefix):])
        seen = set()
        unique = []
        for c in candidates:
            s = c.strip()
            if s and s not in seen:
                unique.append(s)
                seen.add(s)
        return unique

    base_candidates = variant_base_candidates(base_weapon)
    base_norms = [_normalize_for_match(c) for c in base_candidates]
    if required_token is None:
        base_tokens = tokenize_words(base_weapon)
        required_token = base_tokens[0] if base_tokens else None
    required_token_norm = required_token.lower() if required_token else None
    variants = []
    for name, dispo in dispositions.items():
        name_norm = _normalize_for_match(name)
        if any(bn in name_norm or name_norm in bn for bn in base_norms):
            if required_token_norm:
                variant_tokens = tokenize_words(name)
                if required_token_norm not in variant_tokens:
                    continue
            variants.append((name, dispo))
    if not variants and base_weapon in dispositions:
        if not required_token_norm or required_token_norm in tokenize_words(base_weapon):
            variants.append((base_weapon, dispositions[base_weapon]))
    seen = set()
    unique = []
    for name, dispo in variants:
        if name not in seen:
            unique.append((name, dispo))
            seen.add(name)
    return unique


def find_explicit_weapon_mentions(texts, weapon_names, max_candidates=5):
    """Find weapons mentioned as explicit substrings or token sequences in OCR text."""
    scored = {}

    for text in texts:
        stripped = text.strip()
        if not stripped or not re.search(r"[A-Za-z]", stripped):
            continue
        if MR_LINE_RE.search(stripped) or RANK_POLARITY_LINE_RE.fullmatch(stripped):
            continue
        if re.match(r"^[+-]?\s*\d", stripped):
            continue

        line_tokens = tokenize_words(stripped)
        if not line_tokens:
            continue
        normalized_line = _normalize_for_match(stripped)

        # Token ranges in the normalized line. Substring matches must align
        # to token boundaries — otherwise short weapons ("Bo") match inside
        # longer words (a wrapped stat-name fragment like "Bows)").
        token_starts = set()
        token_ends = set()
        cursor = 0
        for tok in line_tokens:
            tok_norm = _normalize_for_match(tok)
            if not tok_norm:
                continue
            idx = normalized_line.find(tok_norm, cursor)
            if idx < 0:
                token_starts = None
                break
            token_starts.add(idx)
            token_ends.add(idx + len(tok_norm))
            cursor = idx + len(tok_norm)

        # Substring matches
        substring_matches = []
        for wname in weapon_names:
            wnorm = _normalize_for_match(wname)
            if not wnorm:
                continue
            match_index = normalized_line.find(wnorm)
            if match_index >= 0:
                substring_matches.append((match_index, len(wnorm), wname))

        if substring_matches:
            substring_matches.sort(key=lambda item: (item[0], -item[1], item[2]))
            best_pos = substring_matches[0][0]
            best_len = max(length for pos, length, _n in substring_matches if pos == best_pos)
            for match_idx, _len, wname in substring_matches:
                if match_idx != best_pos or _len != best_len:
                    continue
                if token_starts is not None and not (
                    match_idx in token_starts and match_idx + _len in token_ends
                ):
                    continue
                base_score = 3.0
                if match_idx == 0:
                    base_score += 1.0
                base_score += len(tokenize_words(wname)) * 0.1
                base_score += SequenceMatcher(
                    None,
                    normalized_line[match_idx:match_idx + len(_normalize_for_match(wname))],
                    _normalize_for_match(wname),
                ).ratio()
                weapon_key = _find_weapon_in_dispo(wname)
                if weapon_key:
                    existing = scored.get(weapon_key)
                    if existing is None or base_score > existing[1]:
                        scored[weapon_key] = (1.0, base_score)

        # Token subsequence matches
        for wname in weapon_names:
            w_tokens = tokenize_words(wname)
            match_idx = _find_token_subsequence(line_tokens, w_tokens)
            if match_idx is None:
                continue
            base_score = SequenceMatcher(None, normalized_line, _normalize_for_match(wname)).ratio()
            base_score += 1.0 if match_idx == 0 else 0.0
            base_score += len(w_tokens) * 0.1
            weapon_key = _find_weapon_in_dispo(wname)
            if weapon_key:
                existing = scored.get(weapon_key)
                if existing is None or base_score > existing[1]:
                    scored[weapon_key] = (1.0, base_score)

    sorted_candidates = sorted(scored.items(), key=lambda item: (-item[1][1], item[0]))
    return [(name, payload[0]) for name, payload in sorted_candidates[:max_candidates]]


def _find_weapon_in_dispo(weapon_name):
    """Find a weapon name in the dispositions dict, trying fuzzy matching."""
    dispositions = _get_dispositions()
    wnorm = _normalize_for_match(weapon_name)
    if wnorm in _dispo_norm_map:
        return _dispo_norm_map[wnorm]
    best = None
    best_score = 0.0
    for name in dispositions:
        score = SequenceMatcher(None, wnorm, _normalize_for_match(name)).ratio()
        if score > best_score and score >= 0.75:
            best_score = score
            best = name
    return best


def variants_from_weapon_line(weapon_line, max_candidates=5):
    """Parse weapon name from the line above stats, expand to variant candidates."""
    dispositions = _get_dispositions()
    tokens = tokenize_words(weapon_line)
    if not tokens:
        return []
    normalized_line = _normalize_for_match(weapon_line)

    def pick_best(candidates):
        if not candidates:
            return None
        best_name = None
        best_score = 0.0
        for name in candidates:
            score = SequenceMatcher(None, normalized_line, _normalize_for_match(name)).ratio()
            if score > best_score:
                best_score = score
                best_name = name
        return best_name

    first_word = tokens[0]
    base_candidate = None

    # Longest prefix match
    prefix_matches = []
    for name in dispositions:
        name_norm = _normalize_for_match(name)
        if name_norm and normalized_line.startswith(name_norm):
            prefix_matches.append((len(name_norm), name))
    if prefix_matches:
        longest = max(length for length, _n in prefix_matches)
        base_candidate = pick_best([name for length, name in prefix_matches if length == longest])

    if base_candidate is None:
        first_word_matches = [name for name in dispositions if first_word in tokenize_words(name)]
        base_candidate = pick_best(first_word_matches)

    if base_candidate is None and len(tokens) >= 2:
        first_two = tokens[:2]
        two_word_matches = []
        for name in dispositions:
            name_tokens = tokenize_words(name)
            if len(name_tokens) >= 2 and name_tokens[:2] == first_two:
                two_word_matches.append(name)
        base_candidate = pick_best(two_word_matches)

    if base_candidate is None:
        base_candidate, _ = best_fuzzy_match(weapon_line, list(dispositions.keys()))

    if base_candidate is None:
        return []

    base_tokens = tokenize_words(base_candidate)
    base_word = base_tokens[0] if base_tokens else first_word
    variants = find_variants(base_candidate, dispositions, required_token=base_word)
    filtered = []
    for name, dispo in variants:
        score = SequenceMatcher(None, normalized_line, _normalize_for_match(name)).ratio()
        filtered.append((name, dispo, score))
    filtered.sort(key=lambda item: -item[2])
    return [(name, dispo) for name, dispo, _score in filtered[:max_candidates]]


def find_weapon_candidates(texts, stat_line_indices=(), max_candidates=5):
    """Fallback: fuzzy-match every OCR line against weapon names, ranked by stat proximity."""
    dispositions = _get_dispositions()
    scores = {}
    closest_stat_distance = {}
    sorted_stat_indices = sorted(stat_line_indices)

    def _min_distance(idx):
        if not sorted_stat_indices:
            return None
        return min(abs(idx - si) for si in sorted_stat_indices)

    for idx, text in enumerate(texts):
        stripped = text.strip()
        if not re.search(r"[A-Za-z]", stripped):
            continue
        if MR_LINE_RE.search(stripped):
            continue
        if re.match(r"^[+-]?\d", stripped):
            continue
        leading_token = re.split(r"[^A-Za-z0-9]+", stripped)[0]
        for candidate_text in {stripped, leading_token}:
            if not candidate_text:
                continue
            candidate, score = best_fuzzy_match(candidate_text, list(dispositions.keys()))
            if not candidate:
                continue
            scores[candidate] = max(scores.get(candidate, 0.0), score)
            distance = _min_distance(idx)
            if distance is not None:
                existing = closest_stat_distance.get(candidate)
                if existing is None or distance < existing:
                    closest_stat_distance[candidate] = distance

    sorted_candidates = sorted(
        scores.items(),
        key=lambda item: (-item[1], closest_stat_distance.get(item[0], float("inf"))),
    )
    return sorted_candidates[:max_candidates]


def best_fuzzy_match(query, choices):
    """Best SequenceMatcher match from a list of choices."""
    normalized_query = _normalize_for_match(query)
    best_name = None
    best_score = 0.0
    for choice in choices:
        score = SequenceMatcher(None, normalized_query, _normalize_for_match(choice)).ratio()
        if score > best_score:
            best_score = score
            best_name = choice
    return best_name, best_score


# ── Enhanced stat name matching ───────────────────────────────────────────────────

def match_stats_to_category(raw_stats, weapon_type):
    """Match raw stat names to canonical API names, weapon-type-aware (run_ocr.py logic).

    For ambiguous stats like "Damage", disambiguates based on weapon type:
    - melee: "Damage" -> "base_damage_/_melee_damage"
    - gun: "Damage" -> "damage"
    """
    results = []
    for stat in raw_stats:
        api_name = _resolve_stat_name(stat.raw_name)
        # Weapon-type disambiguation for generic stat names
        if api_name and weapon_type:
            api_name = _disambiguate_stat(api_name, weapon_type)
        results.append(api_name)
    return results


def _disambiguate_stat(api_name, weapon_type):
    """Disambiguate generic stat names based on weapon type."""
    is_melee = (weapon_type == "melee")
    is_gun = weapon_type in (
        "secondary", "rifle", "shotgun", "sniper", "bow",
        "crossbow", "launcher", "speargun", "robotic", "archgun",
    )
    # "damage" (generic) -> melee_damage for melee, damage for guns
    if api_name == "damage" and is_melee:
        return "base_damage_/_melee_damage"
    # "Melee Damage" is always melee
    if api_name == "base_damage_/_melee_damage" and not is_melee:
        return "damage"
    # Melee-only stats can't exist on guns. OCR commonly misreads plain
    # "Critical Chance" as the slide-attack variant — map it back to the
    # gun stat. Other melee-only stats have no gun counterpart, so they
    # are OCR noise on a gun: unresolve them.
    if is_gun:
        if api_name == "critical_chance_on_slide_attack":
            return "critical_chance"
        if api_name in MELEE_ONLY_STATS:
            return None
    return api_name


# ── Disposition helpers ──────────────────────────────────────────────────────────

_dispositions_cache = None
_dispo_norm_map = None


def _get_dispositions():
    """Load dispositions, preferring live data with fallback to static dispo.json."""
    global _dispositions_cache, _dispo_norm_map
    if _dispositions_cache is None:
        result = _load_live_dispositions()
        if result is None:
            result = _load_static_dispositions()
        _dispositions_cache = result
        _dispo_norm_map = {_normalize_for_match(k): k for k in result}
    return _dispositions_cache


def _load_live_dispositions():
    """Try loading live dispositions from ExportWeapons.json.

    Returns a {name: float} dict on success, or None if fetching fails
    and no cached live data exists.
    """
    try:
        try:
            from dispo_fetcher import get_live_dispositions
        except ModuleNotFoundError:
            from src.dispo_fetcher import get_live_dispositions
        result = get_live_dispositions()
        logger.info("Using live disposition data (%d entries)", len(result))
        return result
    except Exception:
        logger.warning(
            "Live disposition fetch failed, falling back to static dispo.json",
            exc_info=True,
        )
        return None


def _load_static_dispositions():
    """Load dispositions from static dispo.json, flattening variant entries."""
    with open(DATA_DIR / "dispo.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    result = {}
    for weapon_name, data in raw.items():
        result[weapon_name] = float(data.get("disposition", 1.0))
        variants = data.get("variants", {})
        for vname, vdata in variants.items():
            if isinstance(vdata, dict):
                dispo_str = vdata.get("disposition", "1.0")
            else:
                dispo_str = str(vdata)
            result[vname] = float(dispo_str)
    return result


# ── Three-tier weapon detection (replaces _find_weapon_name) ──────────────────────

def _find_weapon_name(text_blocks):
    """Find weapon name using three-tier detection (run_ocr.py logic).

    Tier 1: Explicit substring/token-sequence matches in OCR text.
    Tier 2: Parse weapon line immediately above stats, expand variants.
    Tier 3: Fuzzy fallback across all lines, scored by proximity to stats.

    text_blocks is a list of dicts with 'text' and 'y' keys (from _parse_ocr_text).
    Returns (weapon_name, match_quality) where match_quality is 'exact', 'fuzzy', or None.
    """
    texts = [b["text"] for b in text_blocks]

    # Collect stat line indices for proximity scoring
    stat_line_indices = []
    for idx, text in enumerate(texts):
        parsed = prefer_last_leading_stat_value(normalize_stat_text(text))
        if STAT_LINE_RE.match(parsed):
            stat_line_indices.append(idx)

    # Tier 1: Explicit weapon mentions (substring + token subsequence)
    dispositions = _get_dispositions()
    explicit = find_explicit_weapon_mentions(texts, list(dispositions.keys()), max_candidates=3)
    if explicit:
        weapon_name = explicit[0][0]
        return (weapon_name, "exact")

    # Tier 2: Parse weapon from line above stats, expand variants
    weapon_line = get_weapon_line_above_stats(texts, stat_line_indices)
    if weapon_line:
        variants = variants_from_weapon_line(weapon_line, max_candidates=3)
        if variants:
            return (variants[0][0], "exact")

    # Tier 3: Fuzzy fallback
    fuzzy_candidates = find_weapon_candidates(texts, stat_line_indices, max_candidates=3)
    if fuzzy_candidates:
        weapon_name = fuzzy_candidates[0][0]
        return (weapon_name, "fuzzy")

    # Last resort: try the old fuzzy matching against all weapon names
    weapon_names = _get_weapon_names()
    for text in texts:
        stripped = text.strip()
        if not stripped or len(stripped) < 3:
            continue
        if MR_LINE_RE.search(stripped) or re.match(r"^[+-]?\d", stripped):
            continue
        # Try exact match
        if stripped in weapon_names:
            return (stripped, "exact")
        # Try space/punctuation-stripped
        text_stripped = re.sub(r'[\s\-_.,;:()\[\]{}]+', '', stripped)
        for wname in weapon_names:
            if re.sub(r'[\s\-_.,;:()\[\]{}]+', '', wname) == text_stripped:
                return (wname, "exact")
        # Try fuzzy
        matches = get_close_matches(stripped, weapon_names, n=1, cutoff=0.8)
        if matches:
            return (matches[0], "fuzzy")

    return (None, None)



# Faction damage multiplier: "x0.58 Damage to Infested" or "×0.58 Damage to Infested"
# The multiplier means (1.0 - value) * 100% penalty, e.g. 0.58x → -42%
FACTION_DAMAGE_RE = re.compile(
    r"[x×]\s*(\d+[.,]\d+)\s*(.+)",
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
    "critical chance on slide attack": "critical_chance_on_slide_attack",
    "critical chance for slide attack": "critical_chance_on_slide_attack",
    "critical chance on slide": "critical_chance_on_slide_attack",
    "initial combo": "initial_combo",
    "combo duration": "combo_duration",
    "heavy attack": "heavy_attack_efficiency",
    "heavy attack wind up speed": "heavy_attack_windup_speed",
    "heavy attack windup speed": "heavy_attack_windup_speed",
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
    # Weak point stats (must appear before generic "damage" / "critical chance")
    "weak point damage": "weak_point_damage",
    "weak point critical chance": "weak_point_critical_chance",
    "weak point crit chance": "weak_point_critical_chance",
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

    # Fuzzy: check if any known display name is a substring.
    # Prefer the LONGEST matching display name — "critical chance for slide
    # attack" should match "critical chance on slide attack" (slide CC), not
    # "critical chance" (generic CC with completely different meaning).
    best_display = None
    best_canonical = None
    best_len = 0
    for display, canonical in STAT_NAME_ALIASES.items():
        if len(display) >= 4 and (display in cleaned or cleaned in display):
            if len(display) > best_len:
                best_len = len(display)
                best_display = display
                best_canonical = canonical
    if best_canonical:
        return best_canonical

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
        # If the full string doesn't match, try stripping one leading char.
        # OCR sometimes reads "I" as "Al" (Impact → Almpact) or adds a
        # spurious leading character the engine confused for part of the word.
        if not matches:
            stripped = cleaned[1:]
            if len(stripped) >= 4:
                matches = get_close_matches(stripped, _all_stat_candidates, n=1, cutoff=0.80)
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


def _is_known_stat_name(name: str) -> bool:
    """True when `name` is an exact known stat display name or alias."""
    cleaned = name.strip().lower()
    return cleaned in STAT_NAME_ALIASES or cleaned in _get_stat_abbrev_map()


def _pick_best_scenario(scenarios, merged_texts):
    """Pick the best sign scenario by stat name resolution quality.

    Scores each scenario on:
      - How many stat names resolve to known API names
      - Whether the negative count matches expectations
      - Match confidence via SequenceMatcher
    """
    if not scenarios:
        return None

    best_scenario = None
    best_score = -999.0

    for scenario in scenarios:
        score = 0.0
        for stat in scenario:
            api_name = _resolve_stat_name(stat.raw_name)
            if api_name:
                # Resolved: bonus proportional to match quality
                score += 2.0 + SequenceMatcher(
                    None, stat.raw_name.lower(), api_name.lower()
                ).ratio()
            else:
                # Unresolved: minor penalty
                score -= 0.5

        # Prefer scenarios with proper negative count
        negative_count = sum(1 for s in scenario if s.negative_slot)
        if negative_count == 1:
            score += 1.5
        elif negative_count > 1:
            score -= 5.0  # multiple negatives is invalid for a riven

        if score > best_score:
            best_score = score
            best_scenario = scenario

    return best_scenario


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


    # ── Extract stats using run_ocr.py's cleaner parser ──
    positives = []
    negative = None
    raw_stat_lines = []
    seen_y_regions = []
    needs_review = False
    reasons = []

    # Find the weapon first: the riven title line ("Ax-52 Sati-corimag")
    # must not be parsed as a stat, and weapon names with digits would
    # otherwise match the stat value regex.
    weapon, match_quality = _find_weapon_name(text_blocks)
    title_re = (
        re.compile(rf"(?<!\w){re.escape(weapon)}(?!\w)", re.IGNORECASE)
        if weapon else None
    )

    # Merge wrapped lines (OCR sometimes splits stat names across boxes)
    raw_texts = [b["text"] for b in text_blocks]
    stat_texts = [t for t in raw_texts if not (title_re and title_re.search(t))]
    merged_texts, merged_locked = merge_wrapped_stat_lines(stat_texts)

    # Apply text-level OCR heuristics
    cleaned_texts = []
    for text in merged_texts:
        text = text.replace("λ", "%")    # Greek lambda misread as percent
        text = text.replace(",", ".")    # European decimal comma
        cleaned_texts.append(text)

    # Extract raw stats (handles signs, x-prefix multipliers, units)
    raw_stats, stat_line_indices = extract_raw_stats(cleaned_texts)
    for stat, idx in zip(raw_stats, stat_line_indices):
        stat.locked = bool(merged_locked[idx]) if idx < len(merged_locked) else False

    # Apply value-level OCR heuristics
    for stat in raw_stats:
        # Fix missing decimal: OCR reads "1071%" when it should be "107.1%"
        if abs(stat.value) > 500 and stat.unit == "%":
            val_str = f"{abs(stat.value):.1f}"
            if "." not in str(abs(int(stat.value))) or val_str.endswith(".0"):
                corrected = stat.value / 10
                if abs(corrected) < 500:
                    stat.value = round(corrected, 1)
        # Fix '+' misread as leading '4' (e.g. "+3.2" -> "43.2")
        stripped = stat.raw_text.strip()
        sign_match = re.match(r"^([+-])", stripped)
        if not sign_match and re.match(r"^4\d*\.\d", stripped):
            val_str = str(stat.value)
            if val_str.startswith("4") and "." in val_str:
                try:
                    corrected = float(val_str[1:])
                    if 0 < corrected < 500:
                        stat.value = round(corrected, 1)
                except ValueError:
                    pass

    # Filter OCR noise: entries whose stat name can't be resolved AND
    # looks like garbage (very short — real stat names are ≥ 4 chars).
    # Without this, OCR artifacts like "3nn" steal the negative slot
    # from real stats that are missing their sign prefix.
    raw_stats = [
        s for s in raw_stats
        if _resolve_stat_name(s.raw_name) is not None
        or len(s.raw_name.strip()) >= 4
    ]

    # Generate sign scenarios and pick the best one
    best_scenario = _pick_best_scenario(
        generate_sign_scenarios(raw_stats), merged_texts
    )

    if best_scenario is None:
        # No stats found at all — return early
        return {
            "weapon": "",
            "positives": [],
            "negative": None,
            "rolls": 0,
            "mr": None,
            "avg_confidence": round(avg_confidence, 3),
            "needs_review": True,
            "review_reasons": ["no stats detected"],
            "ocr_raw_lines": raw_texts,
            "ocr_raw_stat_lines": [],
        }

    # Map merged lines back to closest text_blocks for confidence/y tracking
    def _find_block_for_text(target, blocks):
        best = None
        best_score = 0.0
        target_norm = target.strip().lower()
        for b in blocks:
            b_norm = b["text"].strip().lower()
            if target_norm == b_norm:
                return b
            if b_norm in target_norm or target_norm in b_norm:
                if len(b_norm) > best_score:
                    best_score = len(b_norm)
                    best = b
        return best or blocks[0] if blocks else None

    # Convert RawStatLine entries to stat_entry dicts
    # Known faction damage stats — these use multiplier format (1.32), not %.
    _FACTION_API_NAMES = {"damage_vs_grineer", "damage_vs_corpus", "damage_vs_infested"}

    for stat in best_scenario:
        api_name = _resolve_stat_name(stat.raw_name)

        # Faction damage stats: extract_raw_stats converts x1.32 → +32.0%,
        # but the grading system expects the raw multiplier (1.32). Convert back.
        value = stat.value
        if api_name in _FACTION_API_NAMES:
            stripped = stat.raw_text.strip()
            if stripped.startswith("x") or stripped.startswith("X"):
                value = round(1.0 + stat.value / 100.0, 2)

        # Find matching text_block for y-position
        matched_block = _find_block_for_text(stat.raw_text, text_blocks)
        block_y = matched_block["y"] if matched_block else 0
        block_conf = matched_block["confidence"] if matched_block else 0.5

        # Y-proximity dedup
        overlaps = any(abs(block_y - prev_y) < 12 for prev_y, _ in seen_y_regions)
        if overlaps and api_name is None:
            continue

        seen_y_regions.append((block_y, 15))
        raw_stat_lines.append(stat.raw_text)

        # Determine explicit sign from the original OCR text
        stripped = stat.raw_text.strip()
        explicit_sign = None
        if stripped.startswith("+"):
            explicit_sign = "+"
        elif stripped.startswith("-"):
            explicit_sign = "-"

        stat_entry = {
            "value": value,
            "ocr_name": stat.raw_name,
            "api_name": api_name,
            "confidence": block_conf,
            "locked": stat.locked,
        }
        stat_entry["_y"] = block_y
        stat_entry["_explicit_sign"] = explicit_sign

        if stat.negative_slot:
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
    # Case 1: -recoil → move to positives (reduced recoil is good).
    # Only when the sign was read as '-': the negative slot is assigned by
    # position when OCR drops the sign (the negative is always the bottom
    # line in-game), so a recoil with a '+' sign or no sign is the +recoil
    # curse and must stay the negative.
    if negative is not None and negative.get("api_name") == "weapon_recoil":
        if negative.get("_explicit_sign") == "-":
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

    # ── Weapon-type-aware stat disambiguation ──
    # After weapon is known, disambiguate generic stat names like "Damage"
    # (melee → melee_damage, gun → damage)
    if weapon:
        weapon_type = _get_weapon_type(weapon)
        for p in positives:
            if p.get("api_name"):
                p["api_name"] = _disambiguate_stat(p["api_name"], weapon_type)
        if negative and negative.get("api_name"):
            negative["api_name"] = _disambiguate_stat(negative["api_name"], weapon_type)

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

    # ── Detect mod rank from MR requirement text (10-18 near weapon name) ──
    mod_rank = None
    if weapon:
        mod_rank = detect_mod_rank(raw_texts, weapon, default_rank=None)
    if mod_rank is None:
        mod_rank = 8  # default: assume max rank

    # ── Determine if needs review ──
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
        "mod_rank": mod_rank,              # int 0-8, detected from MR requirement text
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
        "crossbow", "launcher", "speargun", "robotic", "archgun",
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

    # Stats found only in preprocessed (raw) pass — note but do NOT inject.
    # The current engine chain reads clean images more accurately than the
    # high-contrast preprocessed output, so preprocessed-only stats are
    # almost always OCR noise, not real stats the raw pass missed.
    for rp in raw_positives:
        api = rp.get("api_name", rp.get("ocr_name", "?"))
        issues.append(f"dual-pass: stat only in preprocessed pass — ignoring ({api})")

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
        # Preprocessed pass found a negative the raw pass missed.
        # Don't inject — preprocessed pass is too noisy to trust.
        issues.append(
            f"dual-pass: negative only in preprocessed pass — ignoring "
            f"({rn.get('api_name', rn.get('ocr_name', '?'))})"
        )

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

def _is_stat_like_text(text: str) -> bool:
    """True when OCR text looks like a riven stat line (signed value + name)."""
    line = LOCK_ICON_PREFIX_RE.sub("", normalize_stat_text(text or ""))
    m = STAT_LINE_RE.match(line)
    if not m or not (m.group("sign") or m.group("prefix") or m.group("unit")):
        return False
    return len(re.sub(r"[^A-Za-z]", "", m.group("name") or "")) >= 2


def _mark_visual_locks(image_np: np.ndarray, ocr_results: list) -> list:
    """Prepend a lock glyph to stat lines whose box starts with the padlock icon.

    The recognizer often drops the padlock glyph entirely (no leading "0"), so
    the text-prefix detection in merge_wrapped_stat_lines misses it. The icon
    itself is a dense solid blob at the left edge of the text box, unlike the
    thin strokes of a sign or digit, so detect it from pixels and add the
    prefix the text path already understands.
    """
    import cv2

    gray = image_np.mean(axis=2) if image_np.ndim == 3 else image_np
    out = []
    for item in ocr_results:
        bbox, text, conf = item[0], item[1], item[2]
        prefix = LOCK_ICON_PREFIX_RE.match(normalize_stat_text(text or ""))
        already_locked = bool(prefix and prefix.end() > 0)
        if not already_locked and _is_stat_like_text(text):
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            x0, x1, y0, y1 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
            h = y1 - y0
            if h > 0:
                reg = gray[y0:y1, x0:min(x1, x0 + int(0.85 * h))]
                p50, p99 = np.percentile(reg, [50, 99])
                if p99 - p50 > 10:
                    mask = (reg > p50 + 0.5 * (p99 - p50)).astype(np.uint8)
                    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
                    for i in range(1, n):
                        cw, ch, area = stats[i][2], stats[i][3], stats[i][4]
                        if (ch >= 0.5 * h and cw >= 0.3 * h
                                and area >= 0.5 * cw * ch):
                            text = "0 " + text
                            break
        out.append([bbox, text, conf])
    return out


def _cluster_ocr_boxes(ocr_results: list) -> list:
    """Group OCR boxes into spatially connected clusters (single linkage).

    Two boxes link when their gaps don't exceed a multiple of the smaller box
    height, so thresholds adapt to screenshot resolution/scale.
    """
    boxes = []
    for item in ocr_results:
        bbox, text, conf = item[0], item[1], item[2]
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        boxes.append({
            "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys),
            "text": text, "conf": conf,
        })
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        a = boxes[i]
        ha = a["y1"] - a["y0"]
        for j in range(i + 1, n):
            b = boxes[j]
            hmin = min(ha, b["y1"] - b["y0"])
            gx = max(0.0, max(a["x0"], b["x0"]) - min(a["x1"], b["x1"]))
            gy = max(0.0, max(a["y0"], b["y0"]) - min(a["y1"], b["y1"]))
            if gx <= 1.8 * hmin and gy <= 1.2 * hmin:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(boxes[i])
    return list(clusters.values())


def process_leftright_image(image_bytes: bytes) -> dict:
    """OCR both riven cards of a Kuva reroll comparison screenshot.

    The left card is the old roll and the right card the new roll. Overlay
    panels (e.g. warframe.market listings) can contain duplicate stat text, so
    the two card clusters are picked out by text size and cropped individually.

    Returns {"left": ocr_result, "right": ocr_result} or {"error": ...}.
    """
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    raw_np = _preprocess_raw(image)
    results = _run_ocr(raw_np)
    if not results:
        return {"error": "no text detected"}
    scale = raw_np.shape[1] / image.size[0]

    cards = []
    for cluster in _cluster_ocr_boxes(results):
        stat_boxes = [b for b in cluster if _is_stat_like_text(b["text"])]
        if len(stat_boxes) < 2:
            continue
        heights = sorted((b["y1"] - b["y0"]) / scale for b in stat_boxes)
        cards.append((heights[len(heights) // 2], cluster))
    if len(cards) < 2:
        return {"error": "could not find two riven cards"}
    cards.sort(key=lambda t: t[0], reverse=True)
    chosen = sorted(cards[:2], key=lambda t: min(b["x0"] for b in t[1]))

    out = {}
    w, h_img = image.size
    for side, (_, cluster) in zip(("left", "right"), chosen):
        x0 = min(b["x0"] for b in cluster) / scale
        x1 = max(b["x1"] for b in cluster) / scale
        y0 = min(b["y0"] for b in cluster) / scale
        y1 = max(b["y1"] for b in cluster) / scale
        pad = max(6, int(0.04 * max(x1 - x0, y1 - y0)))
        crop = image.crop((
            max(0, int(x0) - pad), max(0, int(y0) - pad),
            min(w, int(x1) + pad), min(h_img, int(y1) + pad),
        ))
        out[side] = _process_image(crop, detect_card=False)
    return out


def process_riven_image(image_bytes: bytes) -> dict:
    """Process a riven screenshot and return structured data.

    Runs two OCR passes: raw (grayscale only, primary) and preprocessed
    (bilateral + threshold, cross-check). Raw pass is primary because the
    current OCR engine chain reads cleaner images more accurately than the
    high-contrast adaptive-threshold output.

    Args:
        image_bytes: Raw image file bytes (PNG, JPG, etc.)

    Returns:
        dict with keys: weapon, positives, negative, rolls, mr,
                        avg_confidence, needs_review, review_reasons,
                        ocr_raw_lines, ocr_raw_stat_lines,
                        confidence_score, dual_pass_agreement
    """
    # Open image with PIL
    image = Image.open(io.BytesIO(image_bytes))

    # Ensure RGB
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    return _process_image(image)


def _process_image(image: Image.Image, detect_card: bool = True) -> dict:
    """OCR one riven card image (PIL) into structured riven data."""
    # ── Card detection: crop to card bounds if possible ──
    if detect_card:
        card_bounds = _detect_card_bounds(image)
        if card_bounds is not None:
            x, y, cw, ch = card_bounds
            image = image.crop((x, y, x + cw, y + ch))

    # ── Main pass: raw (grayscale + upscale, no filter/threshold) ──
    # Raw is primary because the current engine chain (PaddleOCR/RapidOCR/EasyOCR)
    # reads cleaner images more accurately than high-contrast binary output.
    raw_np = _preprocess_raw(image)
    ocr_results = _run_ocr(raw_np)
    ocr_results = _mark_visual_locks(raw_np, ocr_results)
    result = _parse_ocr_text(ocr_results)

    # ── Cross-check pass: preprocessed (bilateral + adaptive threshold) ──
    # Used only to catch stats the raw pass might have missed — disagreements
    # are noted in review_reasons but don't override the primary parse.
    pre_np = _preprocess_image(image)
    pre_ocr_results = _run_ocr(pre_np)
    pre_result = _parse_ocr_text(pre_ocr_results)
    result = _merge_ocr_passes(result, pre_result)

    # If rolls not found in main text, do a targeted scan of the bottom region
    if result.get("rolls") is None and "no_text" not in result:
        bottom_rolls = _scan_bottom_for_rolls(image)
        if bottom_rolls is not None:
            result["rolls"] = bottom_rolls
            result["review_reasons"] = [
                r for r in result.get("review_reasons", [])
                if "rolls not detected" not in r
            ]

    # The reroll icon left of the roll counter is sometimes fused into the
    # number by OCR ("54" -> "954"). Re-read the digits alone and adopt that
    # value when it matches the tail of the original.
    if result.get("rolls") is not None and "no_text" not in result:
        fixed_rolls = _strip_reroll_icon(image, result["rolls"])
        if fixed_rolls != result["rolls"]:
            # the dual-pass disagreement was the icon fusion, now resolved
            result["rolls"] = fixed_rolls
            result["review_reasons"] = [
                r for r in result.get("review_reasons", [])
                if "dual-pass: rolls disagreement" not in r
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


def _strip_reroll_icon(image: Image.Image, rolls: int) -> int:
    """Undo the reroll icon being read as a leading digit of the roll count.

    The reroll icon (a small square glyph) sits immediately left of the
    roll counter; OCR sometimes fuses it with the number ("54" -> "954").
    The icon is the only roughly-square glyph there — digits are taller
    than wide — so find it in the binarized bottom strip, re-read the
    digits to its right alone, and adopt that value when it matches the
    tail of the original. Any failure keeps the original value.
    """
    import cv2

    if image.mode != "RGB":
        image = image.convert("RGB")
    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    h, w = filtered.shape
    y_start = int(h * 0.80)
    _, th = cv2.threshold(
        filtered[y_start:, :], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if th.mean() > 128:
        th = 255 - th  # ink is white

    n, _, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    icon = None
    digits = []
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        if x < w * 0.5:
            continue  # roll counter lives on the right half (MR text is left)
        if ch < 10:
            continue  # dust specks and the rank dots
        if cw / ch >= 0.75:
            icon = (x, y, cw, ch)  # square glyph = the reroll icon
        else:
            digits.append(x)
    if icon is None or not digits:
        return rolls

    # Digit components to the right of the icon
    right = [x for x in digits if x >= icon[0]]
    if not right:
        return rolls
    x0 = min(right)
    crop = th[:, x0 - 3:]
    if crop.shape[1] < 8:
        return rolls
    up = cv2.resize(crop, (crop.shape[1] * 5, crop.shape[0] * 5),
                    interpolation=cv2.INTER_CUBIC)
    up_rgb = cv2.cvtColor(up, cv2.COLOR_GRAY2RGB)

    for _, text, _ in _run_ocr(up_rgb):
        m = re.match(r"^\s*0?(\d{1,4})\s*$", text.strip())
        if m:
            val = int(m.group(1))
            if str(rolls).endswith(str(val)):
                return val
    return rolls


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
