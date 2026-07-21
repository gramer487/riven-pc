"""
Feature engineering for ML riven pricing.

Two paths:
- build_features(df) → DataFrame with feature columns (for training)
- engineer_features(...) → dict (for single inference)
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import unquote

import pandas as pd

from grading import GradeCalculator, _FACTION_STATS

PROJECT_DIR = Path(__file__).parent.parent
DATA_DIR = PROJECT_DIR / "data"
CSV_PATH = DATA_DIR / "Rolls & Resources - Rolls(1).csv"
WEAPONS_PATH = DATA_DIR / "weapons.json"
ALIASES_PATH = DATA_DIR / "stat_aliases.json"
MARKET_STATS_PATH = DATA_DIR / "market_stats.json"
STAT_WEIGHTS_PATH = DATA_DIR / "stat_weights.json"

# ── Module-level caches ─────────────────────────────────────────────────────

_csv_index_cache: Optional[Dict[str, dict]] = None
_weapons_cache: Optional[dict] = None
_stat_weights_cache: Optional[Dict[str, dict]] = None
# Weapons where a specific negative is actually GOOD (e.g. 0% base CC weapons)
_WEAPON_NEG_EXCEPTIONS: Dict[str, set] = {
    "felarx": {"critical_chance"},          # 0% base CC — -CC is completely harmless
    "phenmor": {"critical_chance"},          # 0% base CC in incarnon form
    "laetum": {"critical_chance"},           # 0% base CC in incarnon form
    "magistar": {"status_duration"},         # -sd doesn't matter on slam builds
    "ogris": {"status_duration"},            # -sd acceptable on AoE launcher
}


def _get_stat_weights() -> Dict[str, dict]:
    """Lazy-load stat_weights.json with URL-decoded keys."""
    global _stat_weights_cache
    if _stat_weights_cache is None:
        try:
            with open(STAT_WEIGHTS_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            _stat_weights_cache = {unquote(k): v for k, v in raw.items()}
        except (FileNotFoundError, KeyError):
            _stat_weights_cache = {}
    return _stat_weights_cache


def _get_csv_index() -> Dict[str, dict]:
    """Lazy-load and cache the CSV index."""
    global _csv_index_cache
    if _csv_index_cache is None:
        abbrev_map = _load_abbrev_map()
        _csv_index_cache = _build_csv_index(CSV_PATH, abbrev_map)
    return _csv_index_cache


def get_stat_bonus(weapon: str, pos_entries: List[dict]) -> int:
    """Compute how much above trash floor the stats justify.

    Scale: 0 matches = 0, 1 = 50, 2 = 150, 3 = 300.
    Only counts stats in the weapon's CSV Best or Second tier.
    """
    csv_index = _get_csv_index()
    csv_data = csv_index.get(weapon.lower(), {})

    if not csv_data:
        return 0

    best = csv_data.get("best", set())
    second = csv_data.get("second", set())
    good_tiers = best | second

    if not good_tiers:
        return 0

    count = 0
    for e in pos_entries:
        api_name = e.get("api_name", "")
        if api_name and api_name in good_tiers:
            count += 1

    # 0→0, 1→50, 2→150, 3→300
    return {0: 0, 1: 50, 2: 150, 3: 300}.get(count, 300)


def is_hard_kill_neg(weapon: str, neg_api_name: str) -> bool:
    """Check if a negative stat is a hard kill — weight >= 10 with no weapon exception.

    Hard kill = the riven is forced to trash floor regardless of positives.
    Weapon exceptions (e.g. Felarx -cc) bypass the kill.
    """
    if not neg_api_name:
        return False
    weights = _get_stat_weights()
    w = weights.get(neg_api_name, {})
    if w.get("negative_weight", 0) < 10:
        return False
    exceptions = _WEAPON_NEG_EXCEPTIONS.get(weapon.lower(), set())
    if neg_api_name in exceptions:
        return False
    return True


def _load_abbrev_map() -> Dict[str, str]:
    """Load stat_aliases.json and build abbreviation → canonical API name map."""
    with open(ALIASES_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    result: Dict[str, str] = {}
    for canonical, aliases in raw.items():
        result[canonical.lower()] = canonical
        for alias in aliases:
            result[alias.lower()] = canonical
    return result


def _load_incarnon_weapons() -> set:
    """Load set of weapons flagged as incarnon in weapons.json."""
    with open(WEAPONS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        name.lower()
        for name, info in data.items()
        if info.get("flags") and "incarnon" in [f.lower() for f in info["flags"]]
    }


# ── Market stats cache ──────────────────────────────────────────────────────

_market_stats_cache: Optional[dict] = None


def _get_market_stats(weapon: str) -> tuple:
    """Look up market_volume and price_ceiling for a weapon.

    Returns (market_volume: float, price_ceiling: float).
    Uses global defaults for unseen weapons.
    """
    global _market_stats_cache
    if _market_stats_cache is None:
        with open(MARKET_STATS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        _market_stats_cache = data

    entry = _market_stats_cache["weapons"].get(weapon.lower())
    if entry:
        return entry["market_volume"], entry["price_ceiling"]
    defaults = _market_stats_cache["defaults"]
    return defaults["market_volume"], defaults["price_ceiling"]


# ── Collector roll detection ────────────────────────────────────────────────

GUN_COLLECTOR_SET = {"critical_chance", "critical_damage", "multishot"}
MELEE_COLLECTOR_SET = {"critical_damage", "fire_rate_/_attack_speed", "range"}


def _get_weapons() -> dict:
    """Lazy-load weapons.json."""
    global _weapons_cache
    if _weapons_cache is None:
        with open(WEAPONS_PATH, "r", encoding="utf-8") as f:
            _weapons_cache = json.load(f)
    return _weapons_cache


def _check_collector_roll(weapon: str, pos_stat_names: list, has_neg: bool) -> bool:
    """Check if this riven has the universal collector trinity."""
    if not has_neg or len(pos_stat_names) < 3:
        return False

    pos_set = {s for s in pos_stat_names if s}
    if len(pos_set) < 3:
        return False

    weapons = _get_weapons()
    info = weapons.get(weapon)
    if not info:
        for name, data in weapons.items():
            if name.lower() == weapon.lower():
                info = data
                break
    wtype = (info or {}).get("type", "").lower()

    if wtype == "melee":
        return MELEE_COLLECTOR_SET.issubset(pos_set)
    else:
        return GUN_COLLECTOR_SET.issubset(pos_set)


# ── Negative weight helpers ─────────────────────────────────────────────────

def _get_neg_weight(stat_api_name: str) -> int:
    """Get negative weight (0-10) for a stat. Higher = more damaging to value."""
    weights = _get_stat_weights()
    entry = weights.get(stat_api_name, {})
    return entry.get("negative_weight", 0) or 0


def _neg_kills_riven(weapon: str, neg_api_name: str) -> bool:
    """Check if this negative stat kills the riven's value.

    A negative kills the riven if:
    - Its negative_weight >= 9 (kill-stat tier)
    - AND it's not a weapon-specific exception (e.g. Felarx wants -cc)
    - AND it's not the most acceptable neg tier (tier 1) in CSV
    """
    if not neg_api_name:
        return False

    # Weapon-specific exceptions — some weapons WANT this negative
    exceptions = _WEAPON_NEG_EXCEPTIONS.get(weapon.lower(), set())
    if neg_api_name in exceptions:
        return False

    # Check stat_weights
    weight = _get_neg_weight(neg_api_name)
    if weight < 9:
        return False

    # Check CSV — if this negative is in the BEST neg tier (tier 1),
    # it's considered acceptable for this weapon
    csv_index = _get_csv_index()
    csv_data = csv_index.get(weapon.lower(), {})
    neg_tiers = csv_data.get("neg_tiers", [])
    if neg_tiers and len(neg_tiers) > 0:
        if neg_api_name in neg_tiers[0]:
            return False  # Best acceptable neg — doesn't kill

    return True


def _neg_is_good_for_weapon(weapon: str, neg_api_name: str) -> bool:
    """Check if this negative is actually DESIRABLE for this weapon."""
    exceptions = _WEAPON_NEG_EXCEPTIONS.get(weapon.lower(), set())
    return neg_api_name in exceptions


# ── CSV tier features ───────────────────────────────────────────────────────


def _resolve_csv_stat_to_api(csv_stat: str, abbrev_map: Dict[str, str]) -> Optional[str]:
    """Resolve a CSV stat abbreviation like 'CC' → 'critical_chance'."""
    key = csv_stat.lower().strip()
    return abbrev_map.get(key)


def _build_csv_index(csv_path: Path, abbrev_map: Dict[str, str]) -> Dict[str, dict]:
    """Pre-compute CSV tier data for all weapons.

    Returns {weapon_name_lower: {best, second, third sets, neg_tiers list}}."""
    import csv
    import re

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter=",")
        rows = list(reader)

    weapon_pattern = re.compile(r"^\[([^\]]+)\]")
    result: Dict[str, dict] = {}
    current_weapon = None
    current_rows: List[List[str]] = []

    for row in rows:
        if not row or all(c == "" for c in row):
            continue
        first_cell = row[0].strip()
        match = weapon_pattern.match(first_cell)
        if match:
            if current_weapon:
                result[current_weapon.lower()] = _parse_csv_rows(
                    current_rows, abbrev_map
                )
            current_weapon = match.group(1).strip()
            current_rows = [[c.strip() for c in row]]
        elif current_weapon:
            current_rows.append([c.strip() for c in row])

    if current_weapon:
        result[current_weapon.lower()] = _parse_csv_rows(current_rows, abbrev_map)

    return result


def _parse_csv_rows(rows: List[List[str]], abbrev_map: Dict[str, str]) -> dict:
    """Parse accumulated CSV rows for one weapon into tier sets."""
    best: set = set()
    second: set = set()
    third: set = set()
    neg_tiers: List[set] = []

    for row in rows:
        fields = row[1:]  # drop weapon name column
        stat_fields = []
        for f in fields:
            if not f or f.startswith("("):
                break
            stat_fields.append(f)

        tiers: List[List[str]] = []
        current_tier: List[str] = []

        for field in stat_fields:
            parts = [p.strip() for p in field.split(">")]
            for i, part in enumerate(parts):
                if not part:
                    continue
                substats = [s.strip() for s in part.split("/") if s.strip()]
                if i == 0:
                    current_tier.extend(substats)
                else:
                    if current_tier:
                        tiers.append(current_tier)
                        current_tier = []
                    current_tier.extend(substats)

        if current_tier:
            tiers.append(current_tier)

        pos_tiers = tiers[:3]
        neg_raw = tiers[3:]

        if pos_tiers:
            for s in pos_tiers[0]:
                api = _resolve_csv_stat_to_api(s, abbrev_map)
                if api:
                    best.add(api)
        if len(pos_tiers) > 1:
            for s in pos_tiers[1]:
                api = _resolve_csv_stat_to_api(s, abbrev_map)
                if api:
                    second.add(api)
        if len(pos_tiers) > 2:
            for s in pos_tiers[2]:
                api = _resolve_csv_stat_to_api(s, abbrev_map)
                if api:
                    third.add(api)

        for i, tier in enumerate(neg_raw):
            while len(neg_tiers) <= i:
                neg_tiers.append(set())
            for s in tier:
                api = _resolve_csv_stat_to_api(s, abbrev_map)
                if api:
                    neg_tiers[i].add(api)

    return {
        "best": best,
        "second": second,
        "third": third,
        "neg_tiers": neg_tiers,
    }


# ── Feature computation (training) ──────────────────────────────────────────


def _make_attributes(row) -> List[dict]:
    """Build attributes list from a training DataFrame row.

    Converts faction damage values from backup.db percentage format
    (e.g. 57.0 = +57%) to API format (e.g. 1.57 = 1 + 0.57 bonus).
    """
    def _convert_value(stat_name: str, raw_value: float) -> float:
        if stat_name and stat_name in _FACTION_STATS:
            return 1.0 + raw_value / 100.0
        return raw_value

    attrs = [
        {"url_name": row["pos1"], "value": _convert_value(row["pos1"], row["val1"]), "positive": True},
        {"url_name": row["pos2"], "value": _convert_value(row["pos2"], row["val2"]), "positive": True},
    ]
    if pd.notna(row.get("pos3")) and row["pos3"]:
        attrs.append({"url_name": row["pos3"], "value": _convert_value(row["pos3"], row["val3"]), "positive": True})
    if pd.notna(row.get("neg")) and row["neg"]:
        attrs.append({"url_name": row["neg"], "value": _convert_value(row["neg"], row["negVal"]), "positive": False})
    return attrs


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all features for the training dataset.

    Returns a new DataFrame with only feature columns + price target."""
    calc = GradeCalculator()
    abbrev_map = _load_abbrev_map()
    csv_index = _build_csv_index(CSV_PATH, abbrev_map)
    incarnon_weapons = _load_incarnon_weapons()
    stat_weights = _get_stat_weights()  # pre-load to avoid repeated file reads

    print(f"Computing features for {len(df):,} rows...")

    # Cache: weapon → (weapon_type, dispo)
    weapon_cache: Dict[str, tuple] = {}

    rows = []
    skipped = 0

    for _, row in df.iterrows():
        weapon = row["weapon"]
        attrs = _make_attributes(row)
        rank = int(row.get("rank", 8))
        rolls = int(row.get("rollCount", 0))

        # ── Grade features ──
        auction = {
            "item": {
                "weapon_url_name": weapon,
                "attributes": attrs,
                "mod_rank": rank,
            }
        }

        try:
            grades = calc.calculate_grades(auction)
        except KeyError:
            skipped += 1
            continue

        feat = {
            "weapon": weapon,
            "price": row["price"],
            "is_unrolled": 1 if rolls == 0 else 0,
            "has_neg": int(row.get("has_neg", 0)),
            "pattern": row.get("pattern", ""),
            "days_since_post": row.get("days_since_post", 0),
        }

        # Extract grade percentages in order: pos1, pos2, pos3, neg
        pos_grades = [g for g in grades if g.get("positive")]
        neg_grades = [g for g in grades if not g.get("positive")]

        for i in range(3):
            if i < len(pos_grades) and pos_grades[i]["grade_pct"] is not None:
                feat[f"pos{i+1}_grade_pct"] = pos_grades[i]["grade_pct"]
            else:
                feat[f"pos{i+1}_grade_pct"] = None

        if neg_grades and neg_grades[0]["grade_pct"] is not None:
            feat["neg_grade_pct"] = neg_grades[0]["grade_pct"]
        else:
            feat["neg_grade_pct"] = None

        # ── Aggregate positive quality features ──
        pos_pcts = [g["grade_pct"] for g in pos_grades if g["grade_pct"] is not None]
        feat["pos_grade_sum"] = sum(pos_pcts) if pos_pcts else 0.0
        feat["best_pos_grade"] = max(pos_pcts) if pos_pcts else 0.0
        feat["worst_pos_grade"] = min(pos_pcts) if pos_pcts else 0.0
        feat["n_pos"] = len(pos_pcts)

        # Weapon type & disposition
        if weapon in weapon_cache:
            feat["weapon_type"], feat["dispo"] = weapon_cache[weapon]
        else:
            try:
                pairs = calc.get_weapon_info(weapon)
                if pairs:
                    weapon_cache[weapon] = (pairs[0][0], pairs[0][1])
                    feat["weapon_type"] = pairs[0][0]
                    feat["dispo"] = pairs[0][1]
                else:
                    feat["weapon_type"] = "?"
                    feat["dispo"] = 1.0
            except KeyError:
                weapon_cache[weapon] = ("?", 1.0)
                feat["weapon_type"] = "?"
                feat["dispo"] = 1.0

        # ── CSV tier features ──
        csv_data = csv_index.get(weapon.lower(), {})
        all_csv = set()
        if csv_data:
            all_csv.update(csv_data.get("best", set()))
            all_csv.update(csv_data.get("second", set()))
            all_csv.update(csv_data.get("third", set()))

            best_set = csv_data.get("best", set())
            for i in range(3):
                key = f"pos{i+1}_in_best_tier"
                if i < len(pos_grades):
                    stat = pos_grades[i].get("url_name", "")
                    feat[key] = 1 if stat in best_set else 0
                else:
                    feat[key] = 0

            # Neg tier
            neg_tiers = csv_data.get("neg_tiers", [])
            if neg_grades and neg_tiers:
                neg_stat = neg_grades[0].get("url_name", "")
                found_tier = 99
                for ti, tier_set in enumerate(neg_tiers):
                    if neg_stat in tier_set:
                        found_tier = ti + 1  # 1-indexed
                        break
                feat["neg_csv_tier"] = found_tier
            else:
                feat["neg_csv_tier"] = 99

            # Count of positives appearing in ANY CSV tier
            csv_count = 0
            for g in pos_grades:
                if g.get("url_name", "") in all_csv:
                    csv_count += 1
            feat["pos_count_in_csv"] = csv_count
        else:
            for i in range(3):
                feat[f"pos{i+1}_in_best_tier"] = 0
            feat["neg_csv_tier"] = 99
            feat["pos_count_in_csv"] = 0

        # ── Negative weight features (from stat_weights.json) ──
        neg_stat_name = neg_grades[0].get("url_name", "") if neg_grades else ""
        feat["neg_weight"] = _get_neg_weight(neg_stat_name) if neg_stat_name else 0
        feat["neg_kills_riven"] = 1 if _neg_kills_riven(weapon, neg_stat_name) else 0
        feat["neg_good_for_weapon"] = 1 if _neg_is_good_for_weapon(weapon, neg_stat_name) else 0

        # Neg harmlessness (weight 0-2 = truly harmless, from stat_weights)
        sw_entry = stat_weights.get(neg_stat_name, {})
        feat["neg_is_harmless"] = 1 if sw_entry.get("harmless") else 0

        # Interaction: negative impact only matters when positives are decent
        # neg_impact = neg_weight when pos_count_in_csv >= 2, else dampened
        if feat["pos_count_in_csv"] >= 2:
            feat["neg_impact"] = feat["neg_weight"]
        elif feat["pos_count_in_csv"] >= 1:
            feat["neg_impact"] = feat["neg_weight"] * 0.5
        else:
            feat["neg_impact"] = 0  # bad positives → neg weight irrelevant

        # ── Other features ──
        feat["is_incarnon"] = 1 if weapon.lower() in incarnon_weapons else 0

        # ── Market structure features ──
        market_volume, price_ceiling = _get_market_stats(weapon)
        feat["market_volume"] = market_volume
        feat["price_ceiling"] = price_ceiling

        # ── triple_A / quad_A features ──
        triple_a = len(pos_pcts) >= 3 and all(p >= 3.5 for p in pos_pcts[:3])
        feat["triple_A"] = 1 if triple_a else 0

        quad_a = False
        if triple_a and neg_grades and neg_grades[0]["grade_pct"] is not None:
            quad_a = neg_grades[0]["grade_pct"] >= 3.5
        feat["quad_A"] = 1 if quad_a else 0

        # S-tier count among positives
        if triple_a:
            s_count = sum(1 for p in pos_pcts[:3] if p >= 9.5)
        else:
            s_count = 0
        feat["s_pos_count"] = s_count

        # Collector roll: cc cd ms (guns) or cd as range (melee) with any negative
        has_neg = bool(neg_grades)
        stat_names = [row.get("pos1", ""), row.get("pos2", ""), row.get("pos3", "")]
        feat["is_collector_roll"] = 1 if _check_collector_roll(weapon, stat_names, has_neg) else 0

        rows.append(feat)

    print(f"  Computed: {len(rows):,} feature rows ({skipped} skipped)")

    result = pd.DataFrame(rows)

    # Cap extreme grade percentages (rank-0 artifacts, unit mismatches)
    grade_cols = ["pos1_grade_pct", "pos2_grade_pct", "pos3_grade_pct",
                  "neg_grade_pct", "pos_grade_sum", "best_pos_grade", "worst_pos_grade"]
    for col in grade_cols:
        if col in result.columns:
            n_before = (result[col].abs() > 100).sum()
            result[col] = result[col].clip(-100, 100)
            if n_before:
                print(f"  Capped {n_before} extreme values in {col}")

    return result


# ── Feature computation (inference) ─────────────────────────────────────────


def engineer_features(
    weapon: str,
    pos_entries: List[dict],
    neg_entry: Optional[dict],
    rolls: int = 0,
    rank: int = 8,
) -> dict:
    """Compute features for a single riven (inference path).

    pos_entries: list of {api_name, value} dicts from resolve_stats()
    neg_entry: {api_name, value} or None
    """
    calc = GradeCalculator()
    stat_weights = _get_stat_weights()

    # Build attributes in auction format
    attrs = []
    for e in pos_entries:
        if e.get("api_name"):
            attrs.append({
                "url_name": e["api_name"],
                "value": e.get("value", 0) or 0,
                "positive": True,
            })
    if neg_entry and neg_entry.get("api_name"):
        attrs.append({
            "url_name": neg_entry["api_name"],
            "value": neg_entry.get("value", 0) or 0,
            "positive": False,
        })

    auction = {
        "item": {
            "weapon_url_name": weapon,
            "attributes": attrs,
            "mod_rank": rank,
        }
    }

    try:
        grades = calc.calculate_grades(auction)
    except KeyError:
        grades = []

    pos_grades = [g for g in grades if g.get("positive")]
    neg_grades = [g for g in grades if not g.get("positive")]

    feat = {
        "is_unrolled": 1 if rolls == 0 else 0,
        "has_neg": 1 if neg_grades else 0,
    }

    for i in range(3):
        if i < len(pos_grades) and pos_grades[i]["grade_pct"] is not None:
            feat[f"pos{i+1}_grade_pct"] = pos_grades[i]["grade_pct"]
        else:
            feat[f"pos{i+1}_grade_pct"] = None

    feat["neg_grade_pct"] = neg_grades[0]["grade_pct"] if neg_grades else None

    # Aggregate positive quality
    pos_pcts = [g["grade_pct"] for g in pos_grades if g["grade_pct"] is not None]
    feat["pos_grade_sum"] = sum(pos_pcts) if pos_pcts else 0.0
    feat["best_pos_grade"] = max(pos_pcts) if pos_pcts else 0.0
    feat["worst_pos_grade"] = min(pos_pcts) if pos_pcts else 0.0
    feat["n_pos"] = len(pos_pcts)

    # Weapon type & disposition
    try:
        pairs = calc.get_weapon_info(weapon)
        if pairs:
            feat["weapon_type"] = pairs[0][0]
            feat["dispo"] = pairs[0][1]
        else:
            feat["weapon_type"] = "?"
            feat["dispo"] = 1.0
    except KeyError:
        feat["weapon_type"] = "?"
        feat["dispo"] = 1.0

    # CSV tier features
    abbrev_map = _load_abbrev_map()
    csv_index = _build_csv_index(CSV_PATH, abbrev_map)
    csv_data = csv_index.get(weapon.lower(), {})

    all_csv = set()
    if csv_data:
        all_csv.update(csv_data.get("best", set()))
        all_csv.update(csv_data.get("second", set()))
        all_csv.update(csv_data.get("third", set()))

        best_set = csv_data.get("best", set())
        for i in range(3):
            key = f"pos{i+1}_in_best_tier"
            if i < len(pos_grades):
                stat = pos_grades[i].get("url_name", "")
                feat[key] = 1 if stat in best_set else 0
            else:
                feat[key] = 0

        neg_tiers = csv_data.get("neg_tiers", [])
        if neg_grades and neg_tiers:
            neg_stat = neg_grades[0].get("url_name", "")
            found_tier = 99
            for ti, tier_set in enumerate(neg_tiers):
                if neg_stat in tier_set:
                    found_tier = ti + 1
                    break
            feat["neg_csv_tier"] = found_tier
        else:
            feat["neg_csv_tier"] = 99

        csv_count = 0
        for g in pos_grades:
            if g.get("url_name", "") in all_csv:
                csv_count += 1
        feat["pos_count_in_csv"] = csv_count
    else:
        for i in range(3):
            feat[f"pos{i+1}_in_best_tier"] = 0
        feat["neg_csv_tier"] = 99
        feat["pos_count_in_csv"] = 0

    # Negative weight features
    neg_stat_name = neg_grades[0].get("url_name", "") if neg_grades else ""
    feat["neg_weight"] = _get_neg_weight(neg_stat_name) if neg_stat_name else 0
    feat["neg_kills_riven"] = 1 if _neg_kills_riven(weapon, neg_stat_name) else 0
    feat["neg_good_for_weapon"] = 1 if _neg_is_good_for_weapon(weapon, neg_stat_name) else 0

    sw_entry = stat_weights.get(neg_stat_name, {})
    feat["neg_is_harmless"] = 1 if sw_entry.get("harmless") else 0

    # Interaction: neg_impact
    if feat["pos_count_in_csv"] >= 2:
        feat["neg_impact"] = feat["neg_weight"]
    elif feat["pos_count_in_csv"] >= 1:
        feat["neg_impact"] = feat["neg_weight"] * 0.5
    else:
        feat["neg_impact"] = 0

    # Other features
    incarnon_weapons = _load_incarnon_weapons()
    feat["is_incarnon"] = 1 if weapon.lower() in incarnon_weapons else 0

    # Market structure features
    market_volume, price_ceiling = _get_market_stats(weapon)
    feat["market_volume"] = market_volume
    feat["price_ceiling"] = price_ceiling

    # triple_A / quad_A
    triple_a = len(pos_pcts) >= 3 and all(p >= 3.5 for p in pos_pcts[:3])
    feat["triple_A"] = 1 if triple_a else 0

    quad_a = False
    if triple_a and neg_grades and neg_grades[0]["grade_pct"] is not None:
        quad_a = neg_grades[0]["grade_pct"] >= 3.5
    feat["quad_A"] = 1 if quad_a else 0

    if triple_a:
        s_count = sum(1 for p in pos_pcts[:3] if p >= 9.5)
    else:
        s_count = 0
    feat["s_pos_count"] = s_count

    # Collector roll
    has_neg = bool(neg_grades)
    stat_names = [g.get("url_name", "") for g in pos_grades]
    feat["is_collector_roll"] = 1 if _check_collector_roll(weapon, stat_names, has_neg) else 0

    return feat
