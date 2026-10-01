"""Trash-riven detection + live warframe.market base-value price.

A riven is trash when any bonus is worthless (positive_weight <= 2) or
its curse is devastating (negative_weight >= 9), per data/stat_weights.json.
Trash rivens are worth base value — the cheapest ONLINE warframe.market
listing for that weapon's riven.
"""

import json
from pathlib import Path
from urllib.parse import unquote

import requests

DATA_DIR = Path(__file__).parent.parent / "data"
WEIGHTS_PATH = DATA_DIR / "stat_weights.json"
WEAPONS_PATH = DATA_DIR / "weapons.json"
WFM_AUCTIONS_URL = "https://api.warframe.market/v1/auctions/search"
WFM_TIMEOUT = 8

POS_THRESHOLD = 2  # any bonus with positive_weight <= this is worthless
NEG_THRESHOLD = 9  # a curse with negative_weight >= this kills the riven

# Runtime api_name -> stat_weights.json key (after unquote). OCR emits
# these names for stats the weights file stores under different keys.
_WEIGHT_KEY_ALIASES = {
    "damage": "base_damage_/_melee_damage",      # gun base damage (ocr.py _disambiguate_stat)
    "initial_combo": "channeling_damage",        # weights-file name for Initial Combo
    "heavy_attack_efficiency": "channeling_efficiency",
}

_weights_cache: dict | None = None
_url_names_cache: dict | None = None


def _load_weights() -> dict:
    """stat_weights.json with URL-decoded keys, cached; {} if unusable."""
    global _weights_cache
    if _weights_cache is None:
        try:
            with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
                _weights_cache = {unquote(k): v for k, v in json.load(f).items()}
        except (OSError, ValueError, AttributeError):
            _weights_cache = {}
    return _weights_cache


def _weight_entry(api_name, weights: dict) -> dict | None:
    """Weights entry for an OCR api_name, or None when unmappable."""
    if not api_name:
        return None
    key = unquote(str(api_name))
    key = _WEIGHT_KEY_ALIASES.get(key, key)
    entry = weights.get(key)
    return entry if isinstance(entry, dict) else None


def _label(api_name) -> str:
    """Human-readable stat label for reason strings."""
    return unquote(str(api_name)).replace("_", " ").title()


def detect_trash(ocr_result: dict) -> tuple[bool, list[str]]:
    """Score an OCR result against the stat weights.

    Returns (is_trash, reasons). Any bonus with positive_weight <= 2 or
    any curse with negative_weight >= 9 flags the riven. Stats without a
    negative_weight cannot roll a negative variant, so the curse check
    skips them; unmapped api_names are skipped entirely (can't judge).
    """
    weights = _load_weights()
    reasons: list[str] = []

    for entry in ocr_result.get("positives") or []:
        w = _weight_entry(entry.get("api_name"), weights)
        pw = w.get("positive_weight") if w else None
        if pw is not None and pw <= POS_THRESHOLD:
            reasons.append(f"+{_label(entry['api_name'])} (weight {pw})")

    negative = ocr_result.get("negative")
    if negative:
        w = _weight_entry(negative.get("api_name"), weights)
        nw = w.get("negative_weight") if w else None
        if nw is not None and nw >= NEG_THRESHOLD:
            reasons.append(f"−{_label(negative['api_name'])} (weight {nw})")

    return bool(reasons), reasons


def _load_url_names() -> dict:
    """weapons.json display name -> warframe.market url name, cached."""
    global _url_names_cache
    if _url_names_cache is None:
        try:
            with open(WEAPONS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            _url_names_cache = {
                str(info["display"]).lower(): key
                for key, info in data.items()
                if isinstance(info, dict) and info.get("display")
            }
        except (OSError, ValueError, AttributeError):
            _url_names_cache = {}
    return _url_names_cache


def _wfm_url_name(weapon_display: str) -> str:
    """OCR display name -> warframe.market url name ("Ax-52" -> "ax_52")."""
    mapped = _load_url_names().get(str(weapon_display).lower())
    if mapped:
        return mapped
    return str(weapon_display).replace(" ", "_").lower()


def fetch_cheapest_online(weapon_display: str) -> int | None:
    """Cheapest riven listing for the weapon, online sellers ONLY.

    sort_by=price_asc sorts across all sellers and offline sellers are
    usually the cheapest, so the status filter is load-bearing. Offline
    listings are completely disregarded — no fallback. None on failure,
    unknown weapon, or no online listings.
    """
    try:
        resp = requests.get(
            WFM_AUCTIONS_URL,
            params={
                "type": "riven",
                "weapon_url_name": _wfm_url_name(weapon_display),
                "sort_by": "price_asc",
            },
            timeout=WFM_TIMEOUT,
        )
        if resp.status_code != 200:
            return None
        auctions = resp.json().get("payload", {}).get("auctions", [])
    except (requests.RequestException, ValueError):
        return None

    prices = [
        a.get("buyout_price") or a.get("starting_price")
        for a in auctions
        if a.get("owner", {}).get("status", "").lower() in {"ingame", "online"}
        and a.get("visible", True)
        and not a.get("closed", False)
    ]
    prices = [p for p in prices if isinstance(p, (int, float)) and p > 0]
    return int(min(prices)) if prices else None
