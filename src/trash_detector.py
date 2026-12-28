"""Trash-riven detection + live warframe.market base-value price.

A riven is trash when any bonus is worthless (positive_weight <= 2) or
its curse is devastating (negative_weight >= 9), per data/stat_weights.json.
data/trash_exceptions.json exempts stats per weapon (e.g. -Critical Chance
on Laetum/Phenmor/Felarx — they thrive on non-crits).
Trash rivens are worth base value — the cheapest ONLINE warframe.market
listing for that weapon's riven.
"""

import csv
import io
import json
import time
from pathlib import Path
from urllib.parse import unquote

import requests

DATA_DIR = Path(__file__).parent.parent / "data"
WEIGHTS_PATH = DATA_DIR / "stat_weights.json"
WEAPONS_PATH = DATA_DIR / "weapons.json"
EXCEPTIONS_PATH = DATA_DIR / "trash_exceptions.json"
ROLLS_CSV_PATH = DATA_DIR / "Rolls & Resources - Rolls(1).csv"
# The community roll guide lives in a Google Sheet that is updated often —
# fetch its CSV export directly, falling back to the bundled copy offline.
ROLL_GUIDE_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "1OQGKpWXeoPaN0Cy7mTvVZMRcwvZXgIC3EO1AIRAkwDg/export?format=csv&gid=0"
)
ROLL_GUIDE_TTL = 300  # re-fetch the live sheet every 5 minutes
ROLL_GUIDE_TIMEOUT = 10
WFM_AUCTIONS_URL = "https://api.warframe.market/v1/auctions/search"
WFM_RIVEN_WEAPONS_URL = "https://api.warframe.market/v2/riven/weapons"
WFM_TIMEOUT = 8
# warframe.market rules require a descriptive, identifiable User-Agent:
# the python-requests default gets a Cloudflare 403 and browser impersonation
# gets empty results.
WFM_HEADERS = {
    "User-Agent": "Heart/1.0 (+https://github.com/gramer487/riven-pc)",
    "Accept": "application/json",
}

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
_exceptions_cache: dict | None = None
_riven_slugs_cache: set | None = None
_roll_guide_cache: dict | None = None
_roll_guide_checked_at: float = 0.0

# Community roll-guide abbreviations → OCR api_names. "any" is the guide's
# wildcard. "DMG" covers both gun and melee damage (OCR disambiguates).
_CSV_ABBREV = {
    "ms": ("multishot",),
    "fr": ("fire_rate_/_attack_speed",),
    "as": ("fire_rate_/_attack_speed",),
    "dmg": ("damage", "base_damage_/_melee_damage"),
    "cc": ("critical_chance",),
    "cd": ("critical_damage",),
    "sc": ("status_chance",),
    "tox": ("toxin_damage",),
    "heat": ("heat_damage",),
    "cold": ("cold_damage",),
    "elec": ("electric_damage",),
    "ic": ("initial_combo",),
    "ccc": ("chance_to_gain_extra_combo_count",),
    "mc": ("magazine_capacity",),
    "ammo": ("ammo_maximum",),
    "pt": ("punch_through",),
    "pfs": ("projectile_speed",),
    "rls": ("reload_speed",),
    "rec": ("weapon_recoil",),
    "rng": ("range",),
    "wup": ("heavy_attack_windup_speed",),
    "dtg": ("damage_vs_grineer",),
    "dtc": ("damage_vs_corpus",),
    "dti": ("damage_vs_infested",),
    "any": ("any",),
}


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


def _stat_identities(api_name) -> set[str]:
    """All spellings a stat may appear under: OCR api_name + alias target."""
    key = unquote(str(api_name)).lower()
    ids = {key}
    alias = _WEIGHT_KEY_ALIASES.get(key)
    if alias:
        ids.add(alias)
    return ids


def _label(api_name) -> str:
    """Human-readable stat label for reason strings."""
    return unquote(str(api_name)).replace("_", " ").title()


def _load_exceptions() -> dict:
    """trash_exceptions.json {weapon: {positives, negatives}} cached; {} if unusable."""
    global _exceptions_cache
    if _exceptions_cache is None:
        try:
            with open(EXCEPTIONS_PATH, "r", encoding="utf-8") as f:
                _exceptions_cache = json.load(f)
            if not isinstance(_exceptions_cache, dict):
                _exceptions_cache = {}
        except (OSError, ValueError):
            _exceptions_cache = {}
    return _exceptions_cache


def _norm_weapon(name) -> str:
    """Case/space/underscore/hyphen-insensitive weapon matching."""
    return " ".join(str(name).replace("_", " ").replace("-", " ").lower().split())


# Variant affixes stripped when matching exceptions — the community sheet's
# recommendations cover the whole weapon family ("Sobek" includes Kuva Sobek).
_VARIANT_PREFIXES = ("kuva", "tenet", "coda", "prisma", "mara", "secura",
                     "vaykor", "telos", "synoid", "sancti", "rakta", "dex",
                     "ceti", "mutalist", "mk1")
_VARIANT_SUFFIXES = ("prime", "wraith", "vandal")


def _family_name(name) -> str:
    """Base family of a weapon display name: 'Kuva Sobek' -> 'sobek'."""
    norm = _norm_weapon(name)
    for prefix in _VARIANT_PREFIXES:
        if norm.startswith(prefix + " "):
            norm = norm[len(prefix) + 1:]
            break
    for suffix in _VARIANT_SUFFIXES:
        if norm.endswith(" " + suffix):
            norm = norm[: -(len(suffix) + 1)]
            break
    return norm


def _norm_csv_stat(stat: str) -> str:
    """'DMG*' -> 'dmg', 'ELEC(infl)' -> 'elec'."""
    return stat.strip().lower().strip("*").split("(")[0].strip()


def _csv_pos_tiers(row: list[str]) -> list[list[str]]:
    """Best/Second/Third positive tiers of one roll-guide row.

    The three positive columns map one-to-one to the tiers; a '>' inside
    a column pushes the rest of that column into the next tier (Sobek's
    "NONE > MS": Second = NONE, Third = MS). Stats past the third tier
    (the negative region) are dropped.
    """
    tiers: list[list[str]] = [[], [], []]
    for k, cell in enumerate(row[1:4]):
        for j, part in enumerate(cell.split(">")):
            slot = k + j
            if slot >= 3:
                break
            for stat in part.split("/"):
                stat = _norm_csv_stat(stat)
                if stat and stat not in tiers[slot]:
                    tiers[slot].append(stat)
    return tiers


def _csv_2p_combos(pos_tiers: list[list[str]]) -> list[tuple[frozenset, frozenset]]:
    """2-stat combos of a row's non-NONE positive tiers.

    A NONE in a positive tier means the guide blesses a 2p1n roll of the
    other two tiers (e.g. "CC | CD | NONE" -> {CC, CD}). Returns the
    combos as (api_names_a, api_names_b) pairs; empty for rows without
    NONE or with unmappable stats.
    """
    real = [t for t in pos_tiers if "none" not in t]
    if len(real) < 2:
        return []
    combos = []
    for a in real[0]:
        for b in real[1]:
            if a == b:
                continue
            apis_a = _CSV_ABBREV.get(a)
            apis_b = _CSV_ABBREV.get(b)
            if not apis_a or not apis_b:
                continue  # unmappable abbrev — don't bless blindly
            combos.append((frozenset(apis_a), frozenset(apis_b)))
    return combos


def _csv_neg_first(row: list[str]) -> list[str]:
    """Best curses of a roll row — stats before the first '>' in the
    negative column. 'any'/'none' are dropped (no suggestion there)."""
    cell = row[6].strip() if len(row) > 6 else ""
    stats = []
    for stat in cell.split(">")[0].split("/"):
        stat = _norm_csv_stat(stat)
        if stat and stat not in ("any", "none") and stat not in stats:
            stats.append(stat)
    return stats


def _parse_roll_guide(rows) -> dict:
    """{weapon family: roll-guide data} from parsed CSV rows.

    Per family: "positives" — every positive-tier stat across the guide's
    rows for the weapon, in row/tier order (NONE and 'any' dropped);
    "negative" — the best curses, the first negative tier of each row in
    order; "combos" — 2p1n combos the guide blesses (NONE rows, see
    _csv_2p_combos). Weapons match by family (a "Sobek" row covers
    "Kuva Sobek"), same as trash_exceptions.json.
    """
    guide: dict = {}
    weapon = None
    for row in rows:
        if not row or all(not c.strip() for c in row):
            continue
        first = row[0].strip()
        if first.startswith("["):
            weapon = _family_name(first.strip("[]"))
            continue
        if not weapon:
            continue
        entry = guide.setdefault(
            weapon, {"positives": [], "negative": [], "combos": []}
        )
        tiers = _csv_pos_tiers(row)
        for stat in (s for t in tiers for s in t):
            if stat not in ("none", "any") and stat not in entry["positives"]:
                entry["positives"].append(stat)
        for stat in _csv_neg_first(row):
            if stat not in entry["negative"]:
                entry["negative"].append(stat)
        if any("none" in t for t in tiers):
            for combo in _csv_2p_combos(tiers):
                if combo not in entry["combos"]:
                    entry["combos"].append(combo)
    return guide


def _load_roll_guide() -> dict:
    """{weapon family: roll-guide data}, cached.

    Fetches the live Google Sheet CSV every ROLL_GUIDE_TTL seconds. On
    fetch failure the last good parse is kept (retried after the TTL); on
    a cold start with no network, the bundled CSV file is parsed instead.
    """
    global _roll_guide_cache, _roll_guide_checked_at
    now = time.time()
    if _roll_guide_cache is not None and now - _roll_guide_checked_at < ROLL_GUIDE_TTL:
        return _roll_guide_cache
    _roll_guide_checked_at = now

    try:
        resp = requests.get(ROLL_GUIDE_URL, timeout=ROLL_GUIDE_TIMEOUT)
        resp.raise_for_status()
        guide = _parse_roll_guide(csv.reader(io.StringIO(resp.text)))
        if guide:  # never replace a good cache with an empty/garbage export
            _roll_guide_cache = guide
            return _roll_guide_cache
    except (requests.RequestException, ValueError):
        pass

    if _roll_guide_cache is None:
        try:
            with open(ROLLS_CSV_PATH, "r", encoding="utf-8") as f:
                _roll_guide_cache = _parse_roll_guide(csv.reader(f))
        except (OSError, ValueError):
            _roll_guide_cache = {}
    return _roll_guide_cache


def _allows_2p1n(weapon, positives: list[dict]) -> bool:
    """True when the roll guide blesses this exact 2-positive combo."""
    if not weapon:
        return False
    riven = {p.get("api_name") for p in positives}
    if None in riven:
        return False  # an unresolved stat can't be verified
    combos = _load_roll_guide().get(_family_name(weapon), {}).get("combos", [])
    for stat_a, stat_b in combos:
        if (stat_a == frozenset({"any"}) or stat_a & riven) and (
            stat_b == frozenset({"any"}) or stat_b & riven
        ):
            return True
    return False


def _suggest_positives(weapon, riven_names: set) -> list[str]:
    """The guide's best stats (CSV order) the riven lacks, as the guide's
    own abbreviations ("TOX"). One per bad bonus is handed out in
    detect_trash so two junk stats don't get the same suggestion."""
    guide = _load_roll_guide().get(_family_name(weapon), {})
    suggestions = []
    for abbrev in guide.get("positives", []):
        apis = _CSV_ABBREV.get(abbrev)
        if not apis:
            continue  # unmappable abbrev — can't compare, don't suggest
        if not (set(apis) & riven_names):
            suggestions.append(abbrev.upper())
    return suggestions


def _suggest_negative(weapon) -> str | None:
    """The guide's best curse for the weapon, its own abbreviation ("Z")."""
    neg = _load_roll_guide().get(_family_name(weapon), {}).get("negative") or []
    return neg[0].upper() if neg else None


def _excepted_stats(weapon, side: str) -> set[str]:
    """Stat identities excepted for the weapon on its 'positives'/'negatives' list."""
    if not weapon:
        return set()
    ident: set[str] = set()
    for wname, entry in _load_exceptions().items():
        if _family_name(wname) != _family_name(weapon):
            continue
        if not isinstance(entry, dict):
            continue
        for stat in entry.get(side) or []:
            ident |= _stat_identities(stat)
    return ident


def detect_trash(ocr_result: dict, weapon: str | None = None,
                 show_weights: bool = False) -> tuple[bool, list[str]]:
    """Score an OCR result against the stat weights.

    Returns (is_trash, reasons). Any bonus with positive_weight <= 2 or
    any curse with negative_weight >= 9 flags the riven. A result with no
    negative stat at all flags too — every riven has exactly one negative,
    so a missing one means OCR dropped a line and the read is unreliable.
    A 2-positive (2p1n) riven flags unless the community roll guide blesses
    the exact combo (a NONE in one of the weapon's positive tiers, e.g.
    "CC | CD | NONE"). Stats without a negative_weight cannot roll a
    negative variant, so the curse check skips them; unmapped api_names are
    skipped entirely (can't judge). Stats on the weapon's
    trash_exceptions.json entry never flag (e.g. -Critical Chance on
    Laetum/Phenmor/Felarx thrives off non-crits). Exceptions match by
    weapon family — "Sobek" covers "Kuva Sobek".
    Reasons name the triggering stat and suggest the fix from the roll
    guide's best stats ("+Zoom <- suggested stat: MS", "−Status Chance <-
    suggested negative: Z", "2 positives only (2p1n) <- could be 3p1n");
    show_weights (dev mode) appends the weight.
    """
    negative = ocr_result.get("negative")
    if negative is None and "error" not in ocr_result:
        # Every riven has exactly one negative stat — if none was parsed,
        # OCR missed a line and the read can't be trusted. (Error results
        # go through the normal error path instead.)
        return True, ["no negative stat detected"]

    weights = _load_weights()
    excepted_pos = _excepted_stats(weapon, "positives")
    excepted_neg = _excepted_stats(weapon, "negatives")
    reasons: list[str] = []

    positives = ocr_result.get("positives") or []
    if len(positives) == 2 and not _allows_2p1n(weapon, positives):
        # 2 positives + 1 negative is trash unless the roll guide blesses
        # the exact combo (see _load_roll_guide).
        reasons.append("2 positives only (2p1n) <- could be 3p1n")

    riven_names = {e.get("api_name") for e in positives}
    # Each bad bonus takes the next best stat the riven lacks, so two bad
    # stats get two different suggestions (none left -> no suggestion).
    suggestions = _suggest_positives(weapon, riven_names)

    for entry in positives:
        api_name = entry.get("api_name")
        if _stat_identities(api_name) & excepted_pos:
            continue  # weapon exception shields this bonus
        w = _weight_entry(api_name, weights)
        pw = w.get("positive_weight") if w else None
        if pw is not None and pw <= POS_THRESHOLD:
            reason = f"+{_label(api_name)}"
            if show_weights:
                reason += f" (weight {pw})"
            if suggestions:
                reason += f" <- suggested stat: {suggestions.pop(0)}"
            reasons.append(reason)

    if negative:
        api_name = negative.get("api_name")
        if not (_stat_identities(api_name) & excepted_neg):
            w = _weight_entry(api_name, weights)
            nw = w.get("negative_weight") if w else None
            if nw is not None and nw >= NEG_THRESHOLD:
                reason = f"−{_label(api_name)}"
                if show_weights:
                    reason += f" (weight {nw})"
                sugg = _suggest_negative(weapon)
                if sugg:
                    reason += f" <- suggested negative: {sugg}"
                reasons.append(reason)

    return bool(reasons), reasons


def _load_url_names() -> dict:
    """weapons.json display name -> warframe.market url name, cached.

    Nested variants ("Pangolin Prime", "Carmine Penta") map to their parent
    weapon's key — WFM keys rivens by family.
    """
    global _url_names_cache
    if _url_names_cache is None:
        try:
            with open(WEAPONS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            names = {
                str(info["display"]).lower(): key
                for key, info in data.items()
                if isinstance(info, dict) and info.get("display")
            }
            for key, info in data.items():
                if isinstance(info, dict):
                    for var in info.get("variants") or []:
                        names.setdefault(str(var).replace("_", " ").lower(), key)
            _url_names_cache = names
        except (OSError, ValueError, AttributeError):
            _url_names_cache = {}
    return _url_names_cache


def _riven_slugs() -> set[str]:
    """warframe.market riven weapon slugs, cached; empty set on failure."""
    global _riven_slugs_cache
    if _riven_slugs_cache is None:
        try:
            resp = requests.get(WFM_RIVEN_WEAPONS_URL, headers=WFM_HEADERS,
                                timeout=WFM_TIMEOUT)
            resp.raise_for_status()
            _riven_slugs_cache = {w["slug"] for w in resp.json()["data"]}
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return set()
    return _riven_slugs_cache


def _wfm_url_name(weapon_display: str) -> str:
    """OCR display name -> warframe.market riven weapon slug.

    weapons.json keys are exact for base weapons ("Ax-52" -> "ax_52"), but
    variant keys ("kuva_sobek", "braton_prime") aren't valid riven slugs —
    WFM keys rivens by base family ("sobek", "braton").
    """
    mapped = _load_url_names().get(str(weapon_display).lower())
    if not mapped:
        mapped = str(weapon_display).replace(" ", "_").lower()
    slugs = _riven_slugs()
    if not slugs or mapped in slugs:
        return mapped
    family = _family_name(weapon_display).replace(" ", "_")
    if family in slugs:
        return family
    for slug in slugs:
        if slug.startswith(mapped + "_("):  # dark_split_sword_(dual_swords)
            return slug
    return mapped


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
            headers=WFM_HEADERS,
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
