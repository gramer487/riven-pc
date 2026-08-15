"""Live disposition fetching from Warframe Public Export Plus.

Fetches ExportWeapons.json and dict.en.json daily, resolves internal
Lotus localization keys to English weapon names, and returns a flat
{weapon_name: disposition_float} dict.
"""

import json
import logging
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
EXPORT_CACHE = DATA_DIR / "export_weapons_cache.json"
DICT_EN_CACHE = DATA_DIR / "dict_en_cache.json"
LIVE_DISPO_CACHE = DATA_DIR / "live_dispo.json"
CACHE_TTL = 86400  # 24 hours

EXPORT_URL = (
    "https://raw.githubusercontent.com/calamity-inc/"
    "warframe-public-export-plus/senpai/ExportWeapons.json"
)
DICT_URL = (
    "https://raw.githubusercontent.com/calamity-inc/"
    "warframe-public-export-plus/senpai/dict.en.json"
)


def _fetch_json(url: str, cache_path: Path, ttl: int = CACHE_TTL) -> dict:
    """Fetch JSON from URL, caching to disk with TTL."""
    if cache_path.exists():
        age = time.time() - cache_path.stat().st_mtime
        if age < ttl:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

    logger.info("Fetching %s ...", url.rsplit("/", 1)[-1])
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    return data


def get_live_dispositions(force_refresh: bool = False) -> dict[str, float]:
    """Return {weapon_display_name: disposition_float} from live data.

    Fetches ExportWeapons.json and dict.en.json, caching each for 24h.
    Falls back to the last cached processed result if fetching fails.

    Parameters
    ----------
    force_refresh : bool
        If True, bypass the cache and re-fetch from GitHub.
    """
    ttl = 0 if force_refresh else CACHE_TTL

    try:
        export = _fetch_json(EXPORT_URL, EXPORT_CACHE, ttl=ttl)
        dict_en = _fetch_json(DICT_URL, DICT_EN_CACHE, ttl=ttl)
    except Exception:
        logger.warning("Failed to fetch live disposition data", exc_info=True)
        if LIVE_DISPO_CACHE.exists():
            with open(LIVE_DISPO_CACHE, "r", encoding="utf-8") as f:
                return json.load(f)
        raise

    result: dict[str, float] = {}
    for _key, val in export.items():
        if "omegaAttenuation" not in val:
            continue
        name_key = val.get("name", "")
        eng_name = dict_en.get(name_key, "")
        if eng_name:
            result[eng_name] = float(val["omegaAttenuation"])

    # Cache the processed result
    with open(LIVE_DISPO_CACHE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info("Live dispositions: %d weapons cached", len(result))
    return result
