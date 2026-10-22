"""Build-screen OCR — reads every mod and arcane name from a full build screenshot.

A second, self-contained OCR pipeline next to ocr.py (which reads riven
cards). ocr.py / ocr_engine.py are untouched; this module builds its own
RapidOCR engine and post-processes the text against the mod catalogue.

Pipeline:
  1. OCR the whole screenshot (RapidOCR, in-memory PIL image).
  2. Drop rank/polarity junk ("12", "7Y", symbol glyphs).
  3. Match each line against the mod/arcane catalogue from
     data/underframe_data.json — exact first, then fuzzy.
  4. Re-join names wrapped onto two card lines ("Primed Target" + "Cracker").
  5. Pick up a riven card by its generated "<Weapon> <Word>-<Word>" name.
  6. If card-like text is still unmatched, retry with an upscaled and then a
     contrast-enhanced copy of the image and merge the results.
  7. Read each mod/arcane rank from the lit pips under its name (the
     hexagon number is capacity drain, not rank).

Public API:
    read_build(image_path) -> {
        "mods": [{"name", "rank"} in reading order; rank is None if unread],
        "arcanes": [{"name", "rank"}],
        "riven": name or None,
        "unmatched": [card-like lines that matched nothing],
    }

CLI:
    python buildocr.py path/to/build.png
"""

from __future__ import annotations

import json
import logging
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

DATA_FILE = Path(__file__).parent.parent / "data" / "underframe_data.json"

# OCR passes, cheapest first — later passes only run while card-like text
# is still unmatched. (scale factor, preprocessing mode)
OCR_PASSES = [(1, "none"), (2, "none"), (3, "contrast")]

FUZZY_CUTOFF = 0.86      # SequenceMatcher ratio for a fuzzy catalogue match
JOIN_MAX_GAP = 1.2       # max center distance, in line heights, for a wrapped name
JOIN_MIN_OVERLAP = 0.4   # share of the narrower line the two must share in x
ARCANE_MAX_RANK = 5      # every arcane tops out at rank 5

RIVEN_RE = re.compile(r"^[a-z0-9][a-z0-9'&.\- ]*\s+[a-z]+-[a-z]+$", re.IGNORECASE)
_WORDY_RE = re.compile(r"[A-Za-z]{4,}")

logging.getLogger("RapidOCR").setLevel(logging.WARNING)

_engine = None


def _get_engine():
    """Lazy RapidOCR instance (models load on first use)."""
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR()
        # RapidOCR resets its logger to INFO on import — quiet it after.
        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    return _engine


class _Line(NamedTuple):
    text: str
    conf: float
    x0: float
    y0: float
    x1: float
    y1: float


def _normalize(text: str) -> str:
    text = text.replace("’", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def _is_wordy(text: str) -> bool:
    """True for text that could be (part of) a mod name — rejects rank/polarity junk."""
    return bool(_WORDY_RE.search(text))


def _load_catalogue() -> Dict[str, Tuple[str, str, Optional[int]]]:
    """Normalized name -> (display name, kind, max rank).

    kind is 'mod' or 'arcane'; max rank (Fusion Limit) is None when the
    catalogue does not list the mod.
    """
    catalogue: Dict[str, Tuple[str, str, Optional[int]]] = {}
    try:
        with open(DATA_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return catalogue
    for mod in data.get("mods", []):
        name = mod.get("Local Name")
        if name:
            catalogue.setdefault(_normalize(name), (name, "mod", mod.get("Fusion Limit")))
    for name in data.get("exilusMods", []):
        if isinstance(name, str) and name:
            catalogue.setdefault(_normalize(name), (name, "mod", None))
    for arcane in data.get("arcanes", []):
        name = arcane.get("arcane_name")
        if name:
            catalogue.setdefault(_normalize(name), (name, "arcane", None))
    return catalogue


def _lookup(text: str, catalogue: Dict[str, Tuple[str, str, Optional[int]]]
            ) -> Optional[Tuple[str, str, Optional[int]]]:
    """Exact, then fuzzy catalogue match."""
    key = _normalize(text)
    if key in catalogue:
        return catalogue[key]
    best, best_ratio = None, 0.0
    for name, entry in catalogue.items():
        ratio = SequenceMatcher(None, key, name).ratio()
        if ratio > best_ratio:
            best, best_ratio = entry, ratio
    return best if best_ratio >= FUZZY_CUTOFF else None


def _ocr_pass(image: Image.Image, scale: int, mode: str) -> List[_Line]:
    """Run one OCR pass; bboxes are mapped back to native image coordinates."""
    im = image
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    if mode == "contrast":
        im = ImageOps.autocontrast(im.convert("L")).convert("RGB")

    result = _get_engine()(im)
    if isinstance(result, tuple):  # rapidocr 2.x returns (results, elapsed)
        result = result[0]
    txts = getattr(result, "txts", None)
    if txts is not None:  # rapidocr 3.x output object
        boxes = getattr(result, "boxes", None)
        scores = getattr(result, "scores", None)
        items = list(zip(
            [] if boxes is None else boxes,
            txts,
            [0.0] * len(txts) if scores is None else scores,
        ))
    elif isinstance(result, (list, tuple)):  # list of [box, text, score]
        items = list(result)
    else:
        items = []

    lines: List[_Line] = []
    for box, text, conf in items:
        if not isinstance(text, str) or not text.strip():
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        lines.append(_Line(
            text.strip(), float(conf),
            min(xs) / scale, min(ys) / scale, max(xs) / scale, max(ys) / scale,
        ))
    return lines


def _match(lines: List[_Line], catalogue: Dict[str, Tuple[str, str, Optional[int]]]):
    """Match OCR lines to the catalogue. Returns (records, riven, unmatched)."""
    used = [False] * len(lines)
    records: Dict[str, Tuple[str, float, float, float, float]] = {}  # display -> (kind, x0, x1, y0, y1)

    def accept(line: _Line, entry: Tuple[str, str, Optional[int]]) -> None:
        display, kind = entry[0], entry[1]
        if display not in records:
            records[display] = (kind, line.x0, line.x1, line.y0, line.y1)

    # 1) whole lines on their own
    for i, line in enumerate(lines):
        if used[i] or not _is_wordy(line.text):
            continue
        entry = _lookup(line.text, catalogue)
        if entry:
            used[i] = True
            accept(line, entry)

    # 2) names wrapped over two lines on the same card
    for i, line in enumerate(lines):
        if used[i] or not _is_wordy(line.text):
            continue
        line_h = line.y1 - line.y0
        line_cy = (line.y0 + line.y1) / 2
        for j, below in enumerate(lines):
            if used[j] or j == i:
                continue
            below_cy = (below.y0 + below.y1) / 2
            if not 0 < below_cy - line_cy <= JOIN_MAX_GAP * max(line_h, below.y1 - below.y0):
                continue
            overlap = min(line.x1, below.x1) - max(line.x0, below.x0)
            if overlap < JOIN_MIN_OVERLAP * min(line.x1 - line.x0, below.x1 - below.x0):
                continue
            entry = _lookup(line.text + " " + below.text, catalogue)
            if entry:
                used[i] = used[j] = True
                accept(line, entry)
                break

    # 3) riven card — generated "<weapon> <word>-<word>" name, not in catalogue
    riven = None
    for i, line in enumerate(lines):
        if used[i] or not _is_wordy(line.text):
            continue
        if RIVEN_RE.match(line.text.strip()):
            used[i] = True
            if riven is None:
                riven = line.text.strip()

    unmatched = [
        line.text for i, line in enumerate(lines)
        if not used[i] and _is_wordy(line.text)
    ]
    return records, riven, unmatched


def _dedupe(lines: List[_Line]) -> List[_Line]:
    """Drop near-identical lines re-read by later OCR passes."""
    seen = set()
    unique = []
    for line in lines:
        key = (_normalize(line.text), round(line.x0 / 12), round(line.y0 / 12))
        if key not in seen:
            seen.add(key)
            unique.append(line)
    return unique


def _read_ranks(image: Image.Image,
                records: Dict[str, Tuple[str, float, float, float, float]]
                ) -> Dict[str, Optional[int]]:
    """Read each mod card's rank from the lit pips on its rank bar.

    The hexagon badge is capacity drain, not rank, so it can't be used.
    The diamonds under each card are: lit = current rank, dim (grey) =
    ranks still missing. Only the lit ones are counted. Mod pips are cyan,
    arcane pips neutral white.
    """
    arr = np.asarray(image.convert("RGB")).astype(np.int32)
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    pip = (B > 160) & (G > 120) & (G >= R - 10) & (R < 230)
    mn = np.minimum(np.minimum(R, G), B)
    mx = np.maximum(np.maximum(R, G), B)
    white = (mn > 180) & (mx - mn < 40)
    height, width = pip.shape

    # Rank bars are the thin blue line under each card. On a maxed mod the
    # line runs the card's whole width, so a long horizontal run marks the
    # pip row; cards in the same row share it.
    bar_mask = (G > 140) & (B > 190) & (G > R + 20)
    bar_rows: List[int] = []
    for y in range(height):
        run = longest = 0
        for on in bar_mask[y]:
            run = run + 1 if on else 0
            if run > longest:
                longest = run
        if longest >= 40:
            bar_rows.append(y)

    def row_blobs(row: np.ndarray, lo: int, hi: int, max_w: int) -> List[float]:
        """Centers of pip-sized bright runs in one row."""
        blobs, start = [], None
        for x in range(lo, hi):
            on = bool(row[x])
            if on and start is None:
                start = x
            elif not on and start is not None:
                if 2 <= x - start <= max_w:
                    blobs.append((start + x - 1) / 2)
                start = None
        if start is not None and 2 <= hi - start <= max_w:
            blobs.append((start + hi - 1) / 2)
        return blobs

    def regular_pips(centers: List[float]) -> List[float]:
        """The largest evenly-spaced run of blobs — a card's rank pips.

        Card artwork throws off stray bright runs; rank pips are spaced
        almost identically from one to the next.
        """
        centers = sorted(centers)
        if len(centers) < 3:
            return []
        gaps = [b - a for a, b in zip(centers, centers[1:])]
        median = sorted(gaps)[len(gaps) // 2]
        clusters, current = [], [centers[0]]
        for b, gap in zip(centers[1:], gaps):
            if gap > 1.8 * median:
                clusters.append(current)
                current = [b]
            else:
                current.append(b)
        clusters.append(current)
        best: List[float] = []
        for cluster in clusters:
            if len(cluster) < 3 or len(cluster) <= len(best):
                continue
            cg = [b - a for a, b in zip(cluster, cluster[1:])]
            cm = sorted(cg)[len(cg) // 2]
            if all(0.7 * cm <= g <= 1.35 * cm for g in cg):
                best = cluster
        return best

    ranks: Dict[str, Optional[int]] = {}
    for display, (kind, x0, x1, y0, y1) in records.items():
        mask = white if kind == "arcane" else pip
        text_h = max(1.0, y1 - y0)
        cx = (x0 + x1) / 2
        half_w = 0.55 * (x1 - x0) + 0.5 * text_h
        lo = max(0, int(cx - half_w))
        hi = min(width, int(cx + half_w) + 1)
        top = min(height, int(y1 + 2))
        bottom = min(height, int(y1 + 3.5 * text_h))
        max_w = max(3, int(0.6 * text_h))

        # Prefer the card's rank bar; fall back to scanning for a regular
        # pip row when no card in this row has a full (continuous) bar.
        # Arcane slots draw no bar, so they always use the scan.
        below = ([] if kind == "arcane"
                 else [by for by in bar_rows if y1 - 2 <= by <= bottom])
        if below:
            best_row = min(below)
        else:
            best_row, best_count = None, 0
            for y in range(top, bottom):
                count = len(regular_pips(row_blobs(mask[y], lo, hi, max_w)))
                if count > best_count:
                    best_row, best_count = y, count
        if best_row is None:
            ranks[display] = None
            continue

        # Merge detections from neighbouring rows (cards sit 1px apart).
        centers: List[float] = []
        for y in range(max(top, best_row - 2), min(bottom, best_row + 3)):
            centers.extend(row_blobs(mask[y], lo, hi, max_w))
        centers.sort()
        merged = centers[:1]
        for c in centers[1:]:
            if c - merged[-1] > 0.25 * text_h:  # same pip seen on a nearby row
                merged.append(c)
        pips = regular_pips(merged)
        ranks[display] = len(pips) if pips else None
    return ranks


def read_build(image_path) -> dict:
    """Read every mod/arcane name from a build screenshot."""
    catalogue = _load_catalogue()
    image = Image.open(image_path).convert("RGB")

    pool: List[_Line] = []
    records: Dict[str, Tuple[str, float, float, float]] = {}
    riven = None
    unmatched: List[str] = []
    for scale, mode in OCR_PASSES:
        pool = _dedupe(pool + _ocr_pass(image, scale, mode))
        records, riven, unmatched = _match(pool, catalogue)
        if records and not unmatched:
            break

    # Reading order: cards on the same row share a y-band, then left to right.
    items = [
        (name, kind, x0, (y0 + y1) / 2, y1 - y0)
        for name, (kind, x0, x1, y0, y1) in records.items()
    ]
    heights = sorted(item[4] for item in items)
    band = heights[len(heights) // 2] * 3 if heights else 1.0
    items.sort(key=lambda item: (round(item[3] / band), item[2]))

    ranks = _read_ranks(image, records)
    max_ranks = {display: max_rank for display, _kind, max_rank in catalogue.values()}
    mods, arcanes = [], []
    for name, kind, *_ in items:
        max_rank = max_ranks.get(name) if kind == "mod" else ARCANE_MAX_RANK
        rank = ranks.get(name)
        # A count above the card's rank ceiling means the pip row was misread.
        if rank is not None and max_rank is not None and rank > max_rank:
            rank = None
        entry = {"name": name, "rank": rank}
        (mods if kind == "mod" else arcanes).append(entry)
    return {
        "mods": mods,
        "arcanes": arcanes,
        "riven": riven,
        "unmatched": list(dict.fromkeys(unmatched)),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python buildocr.py <screenshot>")
        raise SystemExit(2)
    print(json.dumps(read_build(sys.argv[1]), indent=2))
