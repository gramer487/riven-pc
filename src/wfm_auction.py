"""warframe.market auction link -> OCR-shaped riven result.

Reads an auction through the public entry endpoint and converts it into the
same dict process_riven_image returns, so /appraise can run the normal
grades/trash/DPS pipeline on a link instead of a screenshot. Values are the
card values at the listed mod rank; weapon_url_name is WFM's riven family
slug ("harmony", "sobek").
"""

import json
import re
from pathlib import Path

import requests

from trash_detector import WFM_HEADERS, WFM_TIMEOUT

AUCTION_ENTRY_URL = "https://api.warframe.market/v1/auctions/entry/{}"
WEAPONS_PATH = Path(__file__).parent.parent / "data" / "weapons.json"
AUCTION_LINK_RE = re.compile(r"/auction/([a-f0-9]{24})")

# WFM riven attribute slugs that differ from our canonical stat names
# (OCR api_names / stat_weights.json keys).
_STAT_ALIASES = {
    "blast": "blast_damage",
    "corrosive": "corrosive_damage",
    "gas": "gas_damage",
    "magnetic": "magnetic_damage",
    "radiation": "radiation_damage",
    "viral": "viral_damage",
    "damage_to_orokin": "damage_vs_orokin",
    "damage_to_scaldra": "damage_vs_scaldra",
    "damage_to_techrot": "damage_vs_techrot",
    "heavy_attack_wind_up_speed": "heavy_attack_windup_speed",
    "magazine_reloaded_s_when_holstered": "magazine_reload_while_holstered",
    "melee_damage_on_heavy_attack": "heavy_attack_damage",
    "recoil": "weapon_recoil",
    "slam_attack_damage": "slam_damage",
}


def auction_id_from_link(text: str) -> str | None:
    """24-hex auction id from a warframe.market auction link, else None."""
    m = AUCTION_LINK_RE.search(str(text or "").lower())
    return m.group(1) if m else None


def _weapon_display(weapon_url_name: str) -> str:
    """WFM riven slug -> weapons.json display name ("harmony" -> "Harmony")."""
    try:
        with open(WEAPONS_PATH, "r", encoding="utf-8") as f:
            info = json.load(f).get(weapon_url_name)
        if isinstance(info, dict) and info.get("display"):
            return info["display"]
    except (OSError, ValueError, AttributeError):
        pass
    return weapon_url_name.replace("_", " ").title()


def fetch_auction_riven(auction_id: str) -> dict:
    """Fetch a WFM auction and return an OCR-shaped riven result dict.

    Raises ValueError with a user-facing message on a bad or unsupported link.
    """
    try:
        resp = requests.get(AUCTION_ENTRY_URL.format(auction_id),
                            headers=WFM_HEADERS, timeout=WFM_TIMEOUT)
    except requests.RequestException:
        raise ValueError("Could not reach warframe.market — try again later.")
    if resp.status_code != 200:
        raise ValueError(f"Could not load that auction (HTTP {resp.status_code}).")
    try:
        item = resp.json()["payload"]["auction"]["item"]
    except (ValueError, KeyError, TypeError):
        raise ValueError("Could not load that auction.")
    if item.get("type") != "riven":
        raise ValueError("That link is not a riven auction.")

    positives, negative = [], None
    for attr in item.get("attributes") or []:
        api_name = attr.get("url_name")
        entry = {
            "api_name": _STAT_ALIASES.get(api_name, api_name),
            "value": attr.get("value"),
        }
        if attr.get("positive", True):
            positives.append(entry)
        else:
            negative = entry

    return {
        "weapon": _weapon_display(str(item.get("weapon_url_name") or "")),
        "positives": positives,
        "negative": negative,
        "rolls": item.get("re_rolls") or 0,
        "mr": item.get("mastery_level"),
        "avg_confidence": 1.0,
        "needs_review": False,
        "review_reasons": [],
        "ocr_raw_lines": [],
        "ocr_raw_stat_lines": [],
        "mod_rank": item.get("mod_rank"),
    }
